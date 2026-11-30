"""Host-only ABI checks: stamped dW roots own complete BF16 shim words."""
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))
from dw_logical_raw import emit_raw_projection
from dw_logical_project import DenseProjection, PANEL_IN, SLAB, compact_waves, projection_waves
from dma_resources import DmaDirection


def test_publication_rejects_stale_or_unowned_words(tmp_path):
    cpp = tmp_path / 'publication.cpp'
    cpp.write_text(r'''
#include "dw_logical_publication.h"
#include <cassert>
struct Buffer { void* bo; uint64_t bytes; };
int main() {
  using dw_logical::Publication;
  auto id=std::make_shared<const allocation_version::Identity>();
  auto wrong=std::make_shared<const allocation_version::Identity>();
  step_graph::Tensor view;
  view.xdna=true; view.dtype="BFloat16"; view.sizes={3,5}; view.strides={5,1};
  auto storage=std::make_shared<Buffer>(Buffer{&view,36});
  Publication<Buffer> p({4,1},{id,6},storage,4,view);
  assert(p.bytes==32 && p.offset==4);
  assert(p.matches({4,1},id,6) && !p.matches({4,0},id,6) && !p.matches({5,1},id,6));
  assert(!p.matches({4,1},id,7) && !p.matches({4,1},wrong,6));
  id.reset(); assert(!p.matches({4,1},wrong,6));
  auto reject=[&](size_t bytes,uint64_t off) {
    bool failed=false;
    try { Publication<Buffer> invalid({4,1},{wrong,6},std::make_shared<Buffer>(Buffer{&view,bytes}),off,view); }
    catch(const std::invalid_argument&) { failed=true; }
    assert(failed);
  };
  reject(34,4); // the logical 30 bytes fit, but an aligned final word does not
  reject(36,2); // the starting word is not owned/aligned
  view.offset=1; reject(36,4); // a subview cannot claim the publication root
}
''')
    output = tmp_path / 'publication'
    subprocess.run(['c++', '-std=c++17', '-I' + str(ROOT / 'xdna_train/_native'), str(cpp), '-o', str(output)], check=True)
    subprocess.run([str(output)], check=True, timeout=15)


def test_dense_and_raw_split_words(tmp_path):
    cpp = tmp_path / 'words.cpp'
    cpp.write_text(r'''
#include "dw_logical_dense.h"
#include "dw_logical_words.h"
#include "raw_gradient_layout.h"
#include "dw_logical_raw.h"
#include <cassert>
#include <iostream>
#include <vector>
int main() {
  dense_linear::WeightLayout dense(189,3,pixel_columns::Layout(7,27));
  std::vector<uint16_t> tiled(dense.chunks*1024);
  std::vector<uint32_t> expanded(dense.k*dense.o,0xFFFFFFFFu), words((expanded.size()+1)/2);
  auto value=[](int64_t ci,int64_t co){return uint16_t(0x7F81u+((ci+co)%126));};
  for (int64_t co=0;co<dense.o;++co)
    for (int64_t ci=0;ci<dense.k;++ci)
      tiled[dense.cell(co,dense.physical_column(ci)).packed_element()]=value(ci,co);
  assert(dense.physical_column(26)==1664 && dense.physical_column(27)==1);
  int commands=0;
  dw_logical::dense_panels(dense,[&](const auto& p){
    // The persisted pixel band is one repeatable descriptor, not one
    // descriptor per physical tile or logical coefficient.
    ++commands;
    for (int64_t tile=0;tile<p.panels;++tile) {
      uint32_t local[2048];
      dw_logical_words::widen_dense_tile(tiled.data()+p.source_bf16+tile*p.source_panel_step,local);
      for (int64_t co=0;co<p.rows;++co)for(int64_t ci=0;ci<p.columns;++ci) {
        auto& w=expanded[p.target_word+tile*p.target_panel_step+co*p.target_pitch+ci*p.target_step];
        assert(w==0xFFFFFFFFu);w=local[co*64+ci];
      }
    }
  });
  assert(commands==1);
  dw_logical_words::compact(expanded.data(),words.data(),expanded.size(),false);
  for (int64_t i=0;i<int64_t(expanded.size());++i)
    assert(uint16_t(words[i/2]>>((i%2)*16))==value(i%dense.k,i/dense.k));
  assert((words.back()>>16)==0);

  constexpr auto pass_extent=dw_output_layout::pass_values;
  dw_stream::Plan plan;
  plan.cin=129; plan.cout=3; plan.chunks=3; plan.cochunks=1;
  std::vector<dw_output_layout::Pass> passes;
  for(int64_t p=0;p<2;++p){
    std::array<dw_output_layout::Column,6> columns{};
    for(int64_t c=0;c<6;++c)columns[c]={128*p+64*(c/3),c%3};
    passes.emplace_back(129,3,0,columns);
  }
  raw_gradient_layout::Source raw({129,3,dw_stream::CenterFlat{}},plan,std::move(passes),2*pass_extent*4);
  assert(raw.word(128)/2>=pass_extent && raw.word(129)/2<pass_extent);
  std::vector<bool> seen(raw.values,false);
  dw_logical::raw_panels(raw,[&](const auto& p) {
    std::cout<<p.source_f32<<' '<<p.target_word<<' '<<p.output_channels<<' '<<p.input_channels<<' '
             <<p.source_ci_step<<' '<<p.target_ci_step<<' '<<p.target_co_step<<'\n';
    for(int64_t i=0;i<p.input_channels;++i)for(int64_t o=0;o<p.output_channels;++o) {
      const auto d=p.target_word+i*p.target_ci_step+o*p.target_co_step;
      assert(!seen[d]); seen[d]=true;
      assert(int64_t(raw.word(d)/2)==p.source_f32+i*p.source_ci_step+o);
    }
  });
  for(bool lane:seen) assert(lane);
  uint32_t scratch[4]={0x3f808000,0x3f818000,0xffa00000,0};
  uint32_t compact[2]={0,0xffffffff};
  dw_logical_words::compact(scratch,compact,3,true);
  assert(compact[0]==0x3f823f80 && compact[1]==0x00007fc0);
}
''')
    output = tmp_path / 'words'
    subprocess.run(['c++', '-std=c++17', '-I' + str(ROOT / 'xdna_train/_native'),
                    '-I' + str(ROOT / 'xdna_train/_designs'), str(cpp), '-o', str(output)], check=True)
    completed = subprocess.run([str(output)], check=True, timeout=15, capture_output=True, text=True)
    panels = [tuple(map(int, line.split())) for line in completed.stdout.splitlines()]
    assert len(panels) == 17

    direction = SimpleNamespace(MM2S='read', S2MM='write')
    aie = ModuleType('aie.dialects.aie')
    aie.DMAChannelDir = direction
    aiex = ModuleType('aie.dialects.aiex')
    aiex.npu_write32 = lambda **kw: None
    memory = SimpleNamespace(tile=(1, 1), arena='arena', locks=tuple(range(12)))
    slot = SimpleNamespace(frame=SimpleNamespace(frame_bytes=131072), offset=0)
    device = SimpleNamespace(array=SimpleNamespace(shims=[None, (1, 0)], memory=[None, memory]),
        placement=SimpleNamespace(memory=SimpleNamespace(stage=lambda _: SimpleNamespace(frame=lambda _: slot))))
    configured, retired = [], []

    def configure(tile, flow, ch, frames, **kwargs):
        configured.append((tile, flow, ch, frames))
        return len(configured)

    dma = SimpleNamespace(configure=configure, start=lambda *tasks: None,
                          retire_sources=lambda *_: retired.append('source'),
                          retire_copy_epoch=lambda *_: retired.append('epoch'),
                          retire_drained=lambda *_: retired.append('terminal'))
    with patch.dict(sys.modules, {'aie.dialects.aie': aie, 'aie.dialects.aiex': aiex}):
        emit_raw_projection(device, dma, 'source', 'scratch', panels)
    shim = [task for task in configured if task[0] == (1, 0)]
    # The 24 memtile BDs allow 12 sink rectangles per epoch. The first
    # rectangle bank leaves only four of the 16 shim BDs for each source start.
    assert [len(task[3]) for task in shim] == [12, 4, 4, 4, 5, 5]
    assert retired == ['source', 'source', 'epoch', 'terminal']


def test_dense_project_waves_preserve_panel_traffic_and_allocation_bounds():
    for shape in ('189x3x7x27','16128x129x7x2304','25088x4096x0x0'):
        spec=DenseProjection(shape)
        physical,logical=spec.sizes
        bounds={'physical':physical,'logical':logical,'slab':SLAB*4}
        published=0
        for base,values,rects in spec.partitions():
            panels=sum(count for *_,count,ss,ds in spec.panels(rects,base))
            read_bytes=0
            for (workers,visits,_,_,_,repeat,_),reads,writes in projection_waves(spec,base,rects,'physical','slab',8):
                assert 1<=workers<=4 and 0<=repeat<64 and workers*visits==(repeat+1)*len(reads)
                assert len(reads)==len(writes)
                for f in (*reads,*writes):
                    assert repeat+1==f.dimensions[0][0]
                    assert f.offset+sum((d-1)*s for d,s in f.dimensions)+1<=bounds[f.data]
                read_bytes+=sum(f.length*(repeat+1) for f in reads)
            assert read_bytes==panels*PANEL_IN
            for (workers,visits,ni,no,_,repeat,_),(rd,),(wr,) in compact_waves(base,values,'slab','logical',8):
                assert repeat==0 and workers*visits*ni==rd.length and workers*visits*no==wr.length
                assert rd.offset+rd.length<=values*4
                assert wr.offset==published
                published+=wr.length
        assert published==logical


def test_slab_slices_cover_both_tails_and_preserve_fold_bits(monkeypatch):
    # Force real cross-row and K-tail branches at small size. The hardware
    # limit itself is asserted independently in the DMA recorder test.
    import dw_logical_project as proj
    monkeypatch.setattr(proj,'SLAB',256)
    for k,o,c,p in [(513,3,0,0),(189,3,7,27),(455,37,65,7),(129,35,0,0)]:
        spec = DenseProjection(f'{k}x{o}x{c}x{p}')
        projected=[]
        for base,n,rects in spec.partitions():
            assert base%2==0 and n<=proj.SLAB
            lanes=[None]*n
            for src,dst,r,rows,ci,cols,pitch,step,count,ss,ds in spec.panels(rects,base):
                for j in range(count):
                    for rr in range(rows):
                        for column in range(cols):
                            chunk, off = divmod(src+j*ss, 16384)
                            sub, _=divmod(off,4096)
                            kpad=((c+63)//64)*64*p if c else k
                            chunks=(kpad+127)//128*2
                            co_block, tile=divmod(chunk,chunks)
                            output=co_block*128+sub*32+r+rr
                            physical=tile*64+ci+column
                            if c:
                                pixel,channel=divmod(physical,((c+63)//64)*64)
                                logical=channel*p+pixel
                            else:
                                logical=physical
                            target=(dst+j*ds+rr*pitch+column*step)//4
                            assert lanes[target] is None
                            lanes[target]=output*k+logical
            assert all(lane is not None for lane in lanes)
            projected.extend(lanes)
        assert projected==list(range(k*o))
