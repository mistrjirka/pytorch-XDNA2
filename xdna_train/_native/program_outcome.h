#pragma once

#include "program_partition.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <optional>

namespace program_outcome {

struct Core {
  uint32_t column, row, code, data, stack, reserved;
};
struct Image {
  std::string static_identity;
  uint32_t stack_budget;
  std::array<Core, 32> cores;
};
struct Outcome {
  std::string source_identity, request_identity;
  std::variant<Image, program_partition::Rejected> result;
};
constexpr size_t kMaxBytes = 16384, kMaxRequestBytes = 8192;

inline bool identity(const std::string& value) {
  return value.size() == 16 && std::all_of(value.begin(), value.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

// The compiler validates JSON once, then exports this bounded transport. The
// native executor compares opaque canonical request bytes instead of parsing
// JSON or invoking Python while it holds graph/runtime locks.
inline Outcome decode(const std::vector<uint8_t>& bytes, const std::string& source,
                      const std::string& request_id, const std::string& request) {
  auto fail = [] { throw std::invalid_argument("invalid or mismatched compiler program outcome"); };
  if (bytes.size() > kMaxBytes || request.empty() || request.size() > kMaxRequestBytes || !identity(source) || !identity(request_id)) fail();
  size_t position = 0;
  auto number = [&](size_t count) {
    if (position > bytes.size() || count > bytes.size() - position) fail();
    uint64_t value = 0;
    for (size_t i = 0; i < count; ++i) value |= uint64_t(bytes[position++]) << (8 * i);
    return value;
  };
  auto text = [&](size_t count) {
    if (position > bytes.size() || count > bytes.size() - position) fail();
    std::string value(bytes.begin() + position, bytes.begin() + position + count);
    position += count;
    return value;
  };
  if (text(8) != "XDNAOUT1" || number(4) != bytes.size()) fail();
  const auto status = number(4);
  Outcome outcome;
  outcome.source_identity = text(16);
  outcome.request_identity = text(16);
  const auto request_bytes = number(4);
  if (outcome.source_identity != source || outcome.request_identity != request_id ||
      request_bytes > kMaxRequestBytes || text(size_t(request_bytes)) != request) fail();
  if (status == 1) {
    Image image;
    image.static_identity = text(16);
    image.stack_budget = uint32_t(number(4));
    if (!identity(image.static_identity) || !image.stack_budget || image.stack_budget > 65536 || number(4) != 32) fail();
    std::array<bool, 32> seen{};
    for (auto& core : image.cores) {
      core = {uint32_t(number(4)), uint32_t(number(4)), uint32_t(number(4)),
              uint32_t(number(4)), uint32_t(number(4)), uint32_t(number(4))};
      if (core.column >= 8 || core.row < 2 || core.row >= 6 || core.code > 16384 || core.data > 65536 ||
          core.stack > core.reserved || core.reserved != image.stack_budget || core.reserved > core.data) fail();
      const size_t i = core.column * 4 + core.row - 2;
      if (seen[i]) fail();
      seen[i] = true;
    }
    outcome.result = std::move(image);
  } else if (status == 2) {
    const auto resource = number(4), required = number(8), capacity = number(8);
    constexpr std::array<uint64_t, 3> capacities{16384, 65536, 524288};
    if (resource >= capacities.size() || capacity != capacities[size_t(resource)] || required <= capacity ||
        required > uint64_t(std::numeric_limits<int64_t>::max())) fail();
    const std::array<program_partition::Resource, 3> resources{
        program_partition::Resource::Code, program_partition::Resource::CoreData, program_partition::Resource::MemoryTileData};
    outcome.result = program_partition::Rejected{resources[size_t(resource)], int64_t(required), int64_t(capacity)};
  } else {
    fail();
  }
  if (position != bytes.size()) fail();
  return outcome;
}

// A missing transport is pending. A malformed or half-published result is an
// error, never a verified split. The image path comes from the cache directory,
// not a path supplied by the transport.
inline std::optional<Outcome> read(const std::filesystem::path& path, const std::string& source,
                                   const std::string& request_id, const std::string& request) {
  if (!identity(source) || !identity(request_id) || request.empty() || request.size() > kMaxRequestBytes)
    throw std::invalid_argument("invalid compiler program outcome request");
  if (!std::filesystem::exists(path)) return std::nullopt;
  const auto size = std::filesystem::file_size(path);
  if (size > kMaxBytes) throw std::invalid_argument("compiler program outcome exceeds transport limit");
  std::vector<uint8_t> bytes(size);
  std::ifstream input(path, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(size)))
    throw std::runtime_error("cannot read compiler program outcome");
  auto outcome = decode(bytes, source, request_id, request);
  const bool image = std::filesystem::is_regular_file(path.parent_path() / "program.xclbin");
  if (image != std::holds_alternative<Image>(outcome.result))
    throw std::invalid_argument("compiler program outcome and image publication disagree");
  return outcome;
}

}  // namespace program_outcome
