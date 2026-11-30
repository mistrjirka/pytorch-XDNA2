"""Host segment pointers retain normalized sources without changing the C ABI."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class HostSegmentInputsTest(unittest.TestCase):
    def test_actual_source_normalization_and_lifetime(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        start=native.index('at::Tensor contiguous_segment_source(')
        normalize=native[start:native.index('// The lazy value of',start)]
        start=native.index('struct PackedSegments {')
        pack=native[start:native.index('void set_virtual_value(',start)]
        start=native.index('bool lazy_source_layout_ok(')
        admission=native[start:native.index('// A tensor that is,',start)]
        source=r'''
#include "conv_pack.h"
#include "state_field_view.h"
#include <cassert>
#include <memory>
#include <vector>
struct XdnaConvRows {const uint16_t* base=nullptr;int64_t block_stride=128,row_stride=128,strips=1,strip_out=3,wp=5;};
namespace at {
constexpr int kBFloat16=0;
struct Tensor {
  std::shared_ptr<std::vector<uint16_t>> owner;
  std::shared_ptr<XdnaConvRows> rows;
  std::array<int64_t,4> shape{2,2,2,3},strides{24,6,3,1};
  int64_t offset=6;int type=kBFloat16,rank=4;bool contiguous_value=false,negative=false,conjugate=false;
  bool defined()const{return bool(owner);}bool is_contiguous()const{return contiguous_value;}
  int scalar_type()const{return type;}int dim()const{return rank;}
  int64_t numel()const{int64_t n=1;for(auto x:shape)n*=x;return n;}
  bool is_neg()const{return negative;}bool is_conj()const{return conjugate;}
  int64_t size(int d)const{return shape[d];}int64_t stride(int d)const{return strides[d];}
  int64_t storage_offset()const{return offset;}
  struct Storage {size_t bytes;size_t nbytes()const{return bytes;}};
  Storage storage()const{return {owner->size()*sizeof(uint16_t)};}
  const void* const_data_ptr()const{return owner->data()+offset;}
  Tensor contiguous()const{
    Tensor out=*this;out.owner=std::make_shared<std::vector<uint16_t>>(numel());out.offset=0;out.rows.reset();out.contiguous_value=true;
    int64_t stride=1;for(int d=4;d-->0;){out.strides[d]=stride;stride*=shape[d];}
    size_t index=0;for(int64_t b=0;b<shape[0];++b)for(int64_t c=0;c<shape[1];++c)
      for(int64_t y=0;y<shape[2];++y)for(int64_t x=0;x<shape[3];++x)
        out.owner->at(index++)=owner->at(offset+b*strides[0]+c*strides[1]+y*strides[2]+x*strides[3]);
    return out;
  }
};
}
int readable=0,readonly=0,row_queries=0;
void make_source_readable(const at::Tensor&){++readable;}
at::Tensor cpu_alias_unchecked(const at::Tensor& source){++readonly;return source;}
struct XdnaLazySegment {at::Tensor source;int up=1,act=0,dy=0,dx=0;float slope=0;};
std::pair<const float*,const float*> affine_data(const XdnaLazySegment&){return {};}
std::shared_ptr<XdnaConvRows> rows_of(const at::Tensor& t){++row_queries;return t.rows;}
'''+normalize+pack+admission+r'''
int main(){
  at::Tensor view;view.owner=std::make_shared<std::vector<uint16_t>>(48);
  for(size_t i=0;i<48;++i)view.owner->at(i)=uint16_t(i+100);
  view.rows=std::make_shared<XdnaConvRows>();view.rows->base=view.owner->data();
  assert(lazy_source_layout_ok(view));
  for(int bad=0;bad<6;++bad){auto changed=view;
    if(bad==0)changed.negative=true;if(bad==1)changed.conjugate=true;
    if(bad==2)changed.offset=47;if(bad==3)changed.strides[0]=-1;
    if(bad==4)changed.rank=3;if(bad==5)changed.type=1;
    assert(!lazy_source_layout_ok(changed));
  }
  auto broadcast=view;broadcast.strides[0]=0;assert(lazy_source_layout_ok(broadcast));
  auto packed=pack_segments({XdnaLazySegment{view}});
  assert(packed.sources.size()==1 && packed.rows.empty() && packed.values.size()==1);
  assert(readonly==1 && readable==1 && row_queries==0 && !packed.values[0].rows);
  std::weak_ptr<std::vector<uint16_t>> normalized=packed.sources.front().owner;
  auto moved=std::move(packed);assert(!normalized.expired());
  size_t index=0;for(int64_t b=0;b<2;++b)for(int64_t c=0;c<2;++c)for(int64_t y=0;y<2;++y)for(int64_t x=0;x<3;++x)
    assert(moved.values[0].src[index++]==uint16_t(106+b*24+c*6+y*3+x));
  moved.sources.clear();assert(normalized.expired());
  auto contiguous=view.contiguous();contiguous.rows=view.rows;
  auto raw=pack_segments({XdnaLazySegment{contiguous}});
  assert(raw.sources.empty() && raw.rows.size()==1 && raw.values[0].rows==view.rows->base);
  assert(readonly==1 && row_queries==1);
  const auto same=contiguous_segment_source(contiguous);
  assert(same.owner==contiguous.owner && readable==2 && readonly==1);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'segments.cpp',Path(directory)/'segments'
            cpp.write_text(source)
            result=subprocess.run([compiler,'-std=c++17','-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer',
                                   '-I',str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
