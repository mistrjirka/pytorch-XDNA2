"""Replay logical BF16 demands without caching an allocation or its stamp."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_logical_norm_demand_and_word_envelope(tmp_path):
    source = tmp_path/'demand.cpp'
    source.write_text(r'''
#include "logical_norm_read.h"
#include "dw_logical_publication.h"
#include "loss_reduce_bits.h"
#include <cassert>
#include <unordered_set>

struct Node { std::unordered_set<size_t> logical_bf16_outputs; };
struct Buffer { void* bo; uint64_t bytes; };
int main() {
  step_graph::Tensor root{12,{6},{1},0,"BFloat16"};
  step_graph::Tensor view{12,{3},{1},2,"BFloat16"};
  const auto slice=logical_norm_read::range(view,root);
  assert(slice && slice->offset==4 && slice->bytes==8 && slice->count==3);
  assert(logical_norm_read::fits(*slice,20,8,12));
  assert(!logical_norm_read::fits(*slice,19,8,11));
  view.offset=3;assert(!logical_norm_read::range(view,root));
  view.offset=2;view.strides[0]=2;assert(!logical_norm_read::range(view,root));
  auto cold=std::make_shared<Node>(), replay=std::make_shared<Node>();
  logical_norm_read::demand(std::vector{cold},0,1);
  logical_norm_read::demand(std::vector{replay},0,1);
  assert((cold->logical_bf16_outputs==std::unordered_set<size_t>{1}));
  assert((replay->logical_bf16_outputs==std::unordered_set<size_t>{1}));
  auto old_id=std::make_shared<const allocation_version::Identity>();
  auto next_id=std::make_shared<const allocation_version::Identity>();
  auto a=std::make_shared<Buffer>(Buffer{&root,24});
  auto b=std::make_shared<Buffer>(Buffer{&view,24});
  const dw_logical::Publication<Buffer> old_value({0,1},{old_id,1},a,8,root);
  const dw_logical::Publication<Buffer> current({0,1},{next_id,2},b,4,root);
  assert(!old_value.matches({0,1},next_id,2));
  assert(!current.matches({0,0},next_id,2));
  assert(!current.matches({1,1},next_id,2));
  assert(!current.matches({0,1},next_id,1));
  assert(current.matches({0,1},next_id,2) && current.owner->bo!=old_value.owner->bo);
  assert(logical_norm_read::fits(*slice,current.owner->bytes,current.offset,current.bytes));
  assert(current.offset+slice->offset==8);
  const uint16_t memory[]={0,0,0x3f80,0x3f80,0x3f80,0x4300};
  uint32_t sum[loss_reduce_bits::lanes];loss_reduce_bits::begin(sum);
  loss_reduce_bits::update(memory+slice->offset/2,nullptr,sum,slice->count,loss_reduce_bits::norm);
  loss_reduce_bits::finish(sum,loss_reduce_bits::norm,slice->count);
  assert(sum[0]==float_loss_bits::bits(3.f)); // Including the next DMA lane would add 128^2.
}
''')
    binary = source.with_suffix('')
    subprocess.run(['c++','-std=c++17','-O1','-I'+str(ROOT/'xdna_train/_native'),
                    '-I'+str(ROOT/'xdna_train/_designs'),str(source),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
