#pragma once
#include "fp32_fold.h"
#include <array>

// Copy exact published BF16 row bits before widening and reducing per channel.
namespace legacy_conv_bias_plan {
enum class Buffer { Rows, Values, Partial0, Partial1, Sums, Result };
struct Stage {
  size_t tasks;
  std::vector<uint32_t> controls;
  Buffer source, destination;
  row_copy::Plan read, write;
  Stage(size_t n, Buffer src, Buffer dst, size_t source_bytes, size_t dest_bytes)
      : tasks(n), controls(n * fp32_fold::frame / 4, 0), source(src), destination(dst),
        read{source_bytes, n * fp32_fold::frame, {}}, write{n * fp32_fold::frame, dest_bytes, {}} {}
  uint32_t* header(size_t task) { return controls.data() + task * fp32_fold::frame / 4; }
  std::string key() const { return "n" + std::to_string(tasks); }
  std::string args() const { return "--tasks " + std::to_string(tasks); }
};
struct Plan {
  size_t values_bytes, partial_bytes, sums_bytes, result_bytes, frame_bytes = 0;
  std::vector<Stage> stages;
};
inline Plan make(const std::array<int64_t,4>& shape, const window_inputs::RowStorage& rows) {
  using adam_layout::layout_product;
  for (auto n : shape) if (n <= 0) throw std::invalid_argument("bias reduction needs positive NCHW");
  const auto channels = shape[1];
  if ((channels & 1) || channels > 1024) throw std::invalid_argument("bias reduction needs bounded even channels");
  const auto pixels = layout_product(shape[0], layout_product(shape[2], shape[3]));
  const auto elements = layout_product(channels, pixels);
  if (elements > (1 << 18) || rows.bytes > (size_t(1) << 28))
    throw std::invalid_argument("bias reduction exceeds scratch bounds");
  const size_t c = size_t(channels), p = size_t(pixels), blocks = (c + 63) / 64;
  const size_t tasks = p * blocks;
  if (tasks > 2048) throw std::invalid_argument("bias reduction exceeds frame bounds");
  const size_t first_parts = (p + 127) / 128;
  Plan plan{size_t(elements) * 4, c * first_parts * 4, c * 4, c * 2};
  auto add = [&](Stage&& s) {
    plan.frame_bytes += 2 * s.tasks * fp32_fold::frame;
    if (plan.frame_bytes > (size_t(32) << 20)) throw std::invalid_argument("bias reduction exceeds frame memory bound");
    // Each rectangle is a separately drained DMA wave; bound stream size too.
    if (s.read.copies.size() > 16 || s.write.copies.size() > 16)
      throw std::invalid_argument("bias reduction exceeds copy descriptor bound");
    s.read.description(); s.write.description();
    plan.stages.push_back(std::move(s));
  };
  for (size_t first = 0; first < tasks; first += 16) {
    const size_t n = std::min(size_t(16), tasks-first);
    Stage s(n, Buffer::Rows, Buffer::Values, rows.bytes, plan.values_bytes);
    for (size_t j = 0; j < n; ++j) {
      const size_t task = first+j, pix = task / blocks, channel = (task % blocks) * 64;
      const size_t count = std::min(size_t(64), c-channel);
      const size_t spatial = size_t(layout_product(shape[2], shape[3]));
      const size_t b = pix / spatial, local = pix % spatial;
      const size_t y = local / size_t(shape[3]), x = local % size_t(shape[3]);
      const auto source = row_copy::pixel(rows, shape, b, channel, y, x);
      s.header(j)[0] = fp32_fold::widen_mode; s.header(j)[1] = uint32_t(count);
      s.read.add(source, j*fp32_fold::frame+fp32_fold::value_offset, count*2, 1, count*2, count*2);
      s.write.add(j*fp32_fold::frame, (channel*p+pix)*4, 4, count, 4, p*4);
    }
    add(std::move(s));
  }
  size_t remaining = p; Buffer from = Buffer::Values, to = Buffer::Partial0;
  size_t from_bytes = plan.values_bytes;
  do {
    const size_t next = (remaining+127)/128;
    const bool final = next == 1;
    const Buffer dest = final ? Buffer::Sums : to;
    const size_t dest_bytes = final ? plan.sums_bytes : plan.partial_bytes;
    const size_t count = c*next;
    for (size_t first = 0; first < count; first += 16) {
      const size_t n = std::min(size_t(16), count-first);
      Stage s(n, from, dest, from_bytes, dest_bytes);
      for (size_t j = 0; j < n; ++j) {
        const size_t k = first+j, ch = k/next, part = k%next;
        const size_t offset = part*128, amount = std::min(size_t(128), remaining-offset);
        fp32_fold::fold_header(s.header(j), amount, {1,false}, false);
        s.read.add((ch*remaining+offset)*4, j*fp32_fold::frame+fp32_fold::value_offset,
                   amount*4, 1, amount*4, amount*4);
        s.write.add(j*fp32_fold::frame, k*4, 4, 1, 4, 4);
      }
      add(std::move(s));
    }
    remaining = next; from = to; from_bytes = plan.partial_bytes;
    to = to == Buffer::Partial0 ? Buffer::Partial1 : Buffer::Partial0;
  } while (remaining > 1);
  for (size_t first = 0; first < c; first += 128) {
    const size_t count = std::min(size_t(128), c-first);
    Stage s(1, Buffer::Sums, Buffer::Result, plan.sums_bytes, plan.result_bytes);
    s.header(0)[0] = 1; s.header(0)[1] = uint32_t(count);
    s.read.add(first*4, fp32_fold::value_offset, count*4, 1, count*4, count*4);
    s.write.add(0, first*2, count*2, 1, count*2, count*2);
    add(std::move(s));
  }
  return plan;
}
}
