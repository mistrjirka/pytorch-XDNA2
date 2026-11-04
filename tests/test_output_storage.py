"""Output regions must keep logical extents, owners and failure atomicity."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OutputStorageTest(unittest.TestCase):
    def test_output_regions_and_ownership(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler is unavailable")
        source = r'''
#include "output_storage.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <functional>
#include <iostream>
#include <type_traits>

struct Buffer {
  static int roots;
  size_t bytes, offset;
  std::shared_ptr<Buffer> parent;
  std::vector<unsigned char> data;
  explicit Buffer(size_t n, std::shared_ptr<Buffer> p = {}, size_t at = 0)
      : bytes(n), offset(at), parent(std::move(p)), data(parent ? 0 : n, 0xa5) {
    if (!parent) ++roots;
  }
  ~Buffer() { if (!parent) --roots; }
  unsigned char* ptr() { return parent ? parent->ptr() + offset : data.data(); }
};
int Buffer::roots = 0;

window_inputs::OutputBuffer output(size_t bytes) {
  auto rows = window_inputs::output_rows(3, 4, 2, int64_t(bytes / 2), bytes);
  assert(rows);
  auto result = window_inputs::output_buffer(*rows, 1, bytes, 16, 32);
  assert(result);
  return *result;
}

template<class Exception, class Fn> void rejects(Fn fn) {
  bool failed = false;
  try { fn(); } catch (const Exception&) { failed = true; }
  assert(failed);
}

int main() {
  using namespace output_storage;
  static_assert(!std::is_default_constructible_v<Plan>);
  int allocations = 0, views = 0;
  std::vector<size_t> prepared;
  auto allocate_parent = [&](size_t bytes) { ++allocations; return std::make_shared<Buffer>(bytes); };
  auto prepare = [&](const auto& parent, const Region& region) {
    prepared.push_back(region.offset);
    for (size_t b = 0; b < region.output.blocks; ++b) {
      const auto [head, tail] = region.clear_ranges(b);
      std::memset(parent->ptr() + head.offset, 0, head.bytes);
      std::memset(parent->ptr() + tail.offset, 0, tail.bytes);
    }
  };
  auto make_view = [&](const auto& parent, size_t offset, size_t bytes) {
    ++views;
    assert(offset <= parent->bytes && bytes <= parent->bytes - offset);
    return std::make_shared<Buffer>(bytes, parent, offset);
  };
  {
    auto value = allocate<Buffer>(Plan(output(70)), allocate_parent, prepare, make_view);
    assert(allocations == 1 && views == 0 && value.parent == value.first);
    assert(value.additional.empty() && value.first->bytes == 70);
    assert(prepared == std::vector<size_t>{0});
    rejects<std::out_of_range>([&] { value.at(1); });
  }
  assert(Buffer::roots == 0);
  allocations = views = 0; prepared.clear();
  std::shared_ptr<Buffer> saved;
  {
    Plan plan(output(70), {output(130), output(64)});
    assert(plan.first().offset == 0 && plan.additional()[0].offset == 128);
    assert(plan.additional()[1].offset == 320 && plan.bytes() == 384);
    auto value = allocate<Buffer>(plan, allocate_parent, prepare, make_view);
    assert(allocations == 1 && views == 3 && value.first != value.parent);
    assert((prepared == std::vector<size_t>{0, 128, 320}));
    assert(value.at(0)->bytes == 70 && value.at(1)->bytes == 130 && value.at(2)->bytes == 64);
    std::vector<unsigned char> expected(384, 0xa5);
    const std::vector<std::pair<size_t,size_t>> regions{{0,70},{128,130},{320,64}};
    for (const auto [at, bytes] : regions) {
      std::fill(expected.begin()+at, expected.begin()+at+16, 0);
      std::fill(expected.begin()+at+32, expected.begin()+at+bytes, 0);
    }
    assert(value.parent->data == expected);  // gaps and written ranges stay untouched
    value.at(0)->ptr()[20] = 0x11; value.at(1)->ptr()[20] = 0x22;
    assert(value.parent->ptr()[20] == 0x11 && value.parent->ptr()[148] == 0x22);
    saved = value.at(1);
  }
  assert(Buffer::roots == 1 && saved->bytes == 130 && saved->ptr()[20] == 0x22);
  saved.reset(); assert(Buffer::roots == 0);
  {
    auto rows = window_inputs::output_rows(3, 4, 2, 35, 140);
    assert(rows);
    auto blocked = window_inputs::output_buffer(*rows, 2, 70, 16, 32);
    assert(blocked);
    Plan blocks(output(70), {*blocked});
    const auto ranges = blocks.additional()[0].clear_ranges(1);
    assert(ranges.first.offset == 198 && ranges.second.offset == 230);
    auto value = allocate<Buffer>(blocks, allocate_parent, prepare, make_view);
    assert(value.at(1)->bytes == 140);
    for (size_t block = 0; block < 2; ++block) {
      const size_t at = 128 + block * 70;
      assert(value.parent->ptr()[at] == 0 && value.parent->ptr()[at+20] == 0xa5);
      assert(value.parent->ptr()[at+69] == 0);
    }
  }
  assert(Buffer::roots == 0);
  {
    views = 0;
    auto oversized = [](size_t bytes) { return std::make_shared<Buffer>(bytes + 64); };
    auto value = allocate<Buffer>(Plan(output(70)), oversized, prepare, make_view);
    assert(views == 1 && value.parent->bytes == 134 && value.first->bytes == 70);
  }
  assert(Buffer::roots == 0);
  const Plan plan(output(70), {output(130)});
  auto empty = [](size_t) { return std::shared_ptr<Buffer>{}; };
  auto short_buffer = [](size_t n) { return std::make_shared<Buffer>(n - 1); };
  const std::vector<std::function<std::shared_ptr<Buffer>(size_t)>> allocators{empty, short_buffer};
  for (const auto& allocator : allocators) {
    prepared.clear();
    rejects<std::runtime_error>([&] { allocate<Buffer>(plan, allocator, prepare, make_view); });
    assert(prepared.empty() && Buffer::roots == 0);
  }
  for (int failure = 0; failure < 4; ++failure) {
    int preparations = 0, creations = 0;
    auto failing_prepare = [&](const auto& parent, const Region& region) {
      if (preparations++ == failure && failure < 2) throw std::runtime_error("sync failure");
      prepare(parent, region);
    };
    auto failing_view = [&](const auto& parent, size_t offset, size_t bytes) {
      if (creations++ == failure - 2 && failure >= 2) throw std::runtime_error("view failure");
      return make_view(parent, offset, bytes);
    };
    rejects<std::runtime_error>([&] { allocate<Buffer>(plan, allocate_parent, failing_prepare, failing_view); });
    assert(Buffer::roots == 0);
    if (failure < 2) assert(creations == 0);
  }
  auto empty_view = [](const auto&, size_t, size_t) { return std::shared_ptr<Buffer>{}; };
  rejects<std::runtime_error>([&] { allocate<Buffer>(plan, allocate_parent, prepare, empty_view); });
  assert(Buffer::roots == 0);
  auto wrong_view = [](const auto& parent, size_t offset, size_t bytes) {
    return std::make_shared<Buffer>(bytes + 1, parent, offset);
  };
  rejects<std::runtime_error>([&] { allocate<Buffer>(plan, allocate_parent, prepare, wrong_view); });
  assert(Buffer::roots == 0);
  auto invalid = output(70); invalid.blocks = 0;
  rejects<std::invalid_argument>([&] { Plan bad(invalid); });
  rejects<std::overflow_error>([&] { Plan bad(output(SIZE_MAX-16), {output(70)}); });
  rejects<std::overflow_error>([&] { Plan bad(output(70), {output(SIZE_MAX-16)}); });
  assert(Buffer::roots == 0);
  std::cout << "OUTPUT STORAGE CONTRACTS OK\n";
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, exe = Path(folder) / "outputs.cpp", Path(folder) / "outputs"
            cpp.write_text(source)
            subprocess.run([
                compiler, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer", "-fno-pie", "-no-pie", "-I", str(ROOT / "xdna_train/_native"),
                str(cpp), "-o", str(exe),
            ], check=True)
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
