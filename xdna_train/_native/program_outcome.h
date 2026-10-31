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
  std::set<std::string> capabilities;
  std::variant<Image, program_partition::Rejected> result;
};
constexpr size_t kMaxBytes = 16384, kMaxRequestBytes = 8192;

inline bool identity(const std::string& value) {
  return value.size() == 16 && std::all_of(value.begin(), value.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

[[noreturn]] inline void invalid() {
  throw std::invalid_argument("invalid or mismatched compiler program outcome");
}
struct Reader {
  const std::vector<uint8_t>& bytes;
  size_t position = 0;
  uint64_t number(size_t count) {
    if (position > bytes.size() || count > bytes.size() - position || count > 8) invalid();
    uint64_t value = 0;
    for (size_t i = 0; i < count; ++i) value |= uint64_t(bytes[position++]) << (8 * i);
    return value;
  }
  std::string text(size_t count) {
    if (position > bytes.size() || count > bytes.size() - position) invalid();
    std::string value(bytes.begin() + position, bytes.begin() + position + count);
    position += count;
    return value;
  }
};
struct Header {
  uint32_t status;
  std::string source, request_id, canonical_request;
  std::set<std::string> capabilities;
};
inline Header header(Reader& input, const std::string& source, const std::string& request_id) {
  if (input.bytes.size() > kMaxBytes || !identity(source) || !identity(request_id) ||
      input.text(8) != "XDNAOUT2" || input.number(4) != input.bytes.size()) invalid();
  Header value{uint32_t(input.number(4)), input.text(16), input.text(16), {}, {}};
  const auto count = input.number(4);
  if ((value.status != 1 && value.status != 2) || value.source != source || value.request_id != request_id ||
      !count || count > kMaxRequestBytes) invalid();
  value.canonical_request = input.text(size_t(count));
  const auto capabilities = input.number(4);
  if (!capabilities || capabilities > (input.bytes.size() - input.position) / 5) invalid();
  std::string previous;
  for (size_t i = 0; i < capabilities; ++i) {
    const auto length = input.number(4);
    if (!length || length > kMaxRequestBytes) invalid();
    const auto name = input.text(size_t(length));
    if (name <= previous || !value.capabilities.insert(name).second) invalid();
    previous = name;
  }
  return value;
}

// The compiler validates JSON once, then exports this bounded transport. The
// native executor compares opaque canonical request bytes instead of parsing
// JSON or invoking Python while it holds graph/runtime locks.
inline Outcome decode(const std::vector<uint8_t>& bytes, const std::string& source,
                      const std::string& request_id, const std::string& request) {
  if (request.empty() || request.size() > kMaxRequestBytes) invalid();
  Reader input{bytes};
  const auto value = header(input, source, request_id);
  if (value.canonical_request != request) invalid();
  const auto status = value.status;
  Outcome outcome;
  outcome.source_identity = value.source;
  outcome.request_identity = value.request_id;
  outcome.capabilities = value.capabilities;
  if (status == 1) {
    Image image;
    image.static_identity = input.text(16);
    image.stack_budget = uint32_t(input.number(4));
    if (!identity(image.static_identity) || !image.stack_budget || image.stack_budget > 65536 || input.number(4) != 32) invalid();
    std::array<bool, 32> seen{};
    for (auto& core : image.cores) {
      core = {uint32_t(input.number(4)), uint32_t(input.number(4)), uint32_t(input.number(4)),
              uint32_t(input.number(4)), uint32_t(input.number(4)), uint32_t(input.number(4))};
      if (core.column >= 8 || core.row < 2 || core.row >= 6 || core.code > 16384 || core.data > 65536 ||
          core.stack > core.reserved || core.reserved != image.stack_budget || core.reserved > core.data) invalid();
      const size_t i = core.column * 4 + core.row - 2;
      if (seen[i]) invalid();
      seen[i] = true;
    }
    outcome.result = std::move(image);
  } else if (status == 2) {
    const auto resource = input.number(4), required = input.number(8), capacity = input.number(8);
    constexpr std::array<uint64_t, 3> capacities{16384, 65536, 524288};
    if (resource >= capacities.size() || capacity != capacities[size_t(resource)] || required <= capacity ||
        required > uint64_t(std::numeric_limits<int64_t>::max())) invalid();
    const std::array<program_partition::Resource, 3> resources{
        program_partition::Resource::Code, program_partition::Resource::CoreData, program_partition::Resource::MemoryTileData};
    outcome.result = program_partition::Rejected{resources[size_t(resource)], int64_t(required), int64_t(capacity)};
  } else {
    invalid();
  }
  if (input.position != bytes.size()) invalid();
  return outcome;
}

inline std::vector<uint8_t> read_bytes(const std::filesystem::path& path) {
  const auto size = std::filesystem::file_size(path);
  if (size > kMaxBytes) throw std::invalid_argument("compiler program outcome exceeds transport limit");
  std::vector<uint8_t> bytes(size);
  std::ifstream input(path, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(size)))
    throw std::runtime_error("cannot read compiler program outcome");
  return bytes;
}

// Only a lookup key. An inspected header cannot supply executable facts. A
// known request still needs the complete decoder and image-publication check.
inline Header inspect_request(const std::filesystem::path& path, const std::string& source,
                                   const std::string& request_id) {
  const auto bytes = read_bytes(path);
  Reader input{bytes};
  return header(input, source, request_id);
}

// A missing transport is pending. A malformed or half-published result is an
// error, never a verified split. The image path comes from the cache directory,
// not a path supplied by the transport.
inline std::optional<Outcome> read(const std::filesystem::path& path, const std::string& source,
                                   const std::string& request_id, const std::string& request) {
  if (!identity(source) || !identity(request_id) || request.empty() || request.size() > kMaxRequestBytes)
    throw std::invalid_argument("invalid compiler program outcome request");
  if (!std::filesystem::exists(path)) return std::nullopt;
  const auto bytes = read_bytes(path);
  auto outcome = decode(bytes, source, request_id, request);
  const bool image = std::filesystem::is_regular_file(path.parent_path() / "program.xclbin");
  if (image != std::holds_alternative<Image>(outcome.result))
    throw std::invalid_argument("compiler program outcome and image publication disagree");
  return outcome;
}

}  // namespace program_outcome
