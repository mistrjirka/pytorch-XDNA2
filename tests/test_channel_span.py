"""Two-block channel copies preserve payload bits and reject invalid packets."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ChannelSpanTest(unittest.TestCase):
    def test_actual_renderer_and_packet_bounds(self):
        compiler=shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        source=r'''
#include "channel_placement.h"
#include "unary_parameters.h"
#include <array>
#include <cassert>
#include <vector>
int main(){
  for(unsigned rows:{128u,198u}){
    std::array<uint16_t,8192> tile{};
    std::vector<uint16_t> next(rows*64,0xdead);
    auto bits=[](unsigned c,unsigned r){return uint16_t((c*257+r*1031)^0x8000);};
    for(unsigned c=0;c<128;++c)for(unsigned r=0;r<64;++r){
      tile[unary_tile::offset(c/64,r,c%64)]=bits(c,r);
      next[(c%64/8)*rows*8+(c/64*(rows/2)+r)*8+c%8]=bits(128+c,r);
    }
    const auto old_tile=tile;const auto old_next=next;
    for(auto range:{std::array<unsigned,2>{127,2},{63,128},{125,65}})
      for(unsigned ordinal=0;ordinal<16;++ordinal){
        std::array<uint16_t,514> part;part.fill(0xbeef);
        unary_tile::Pixels pixels{0xfffffff8U,0x1fffffffU};
        assert(channel_placement::copy_span_part(tile.data(),next.data(),part.data()+1,
               range[0],range[1],rows,ordinal,pixels));
        assert(part.front()==0xbeef&&part.back()==0xbeef);
        for(unsigned at=0;at<512;++at){
          const unsigned r=ordinal%8*8+at/64,c=ordinal/8*64+at%64;
          const auto expected=r>=3&&r<61&&c<range[1]?bits(range[0]+c,r):uint16_t(0);
          assert(part[at+1]==expected);
        }
      }
    for(unsigned previous_channels:{4u,65u,128u})
      for(auto range:{channel_placement::Range{0,0,0},{0,1,3},{63,60,65},{127,0,1}}) {
        if(range.destination>=previous_channels || range.count>previous_channels-range.destination)continue;
        for(unsigned ordinal=0;ordinal<16;++ordinal) {
          std::array<uint16_t,514> part;part.fill(0xbeef);
          unary_tile::Pixels pixels{0xfffffff8U,0x1fffffffU};
          assert(channel_placement::replace_part(range.count?tile.data():nullptr,next.data(),part.data()+1,
                 range,previous_channels,rows,ordinal,pixels));
          assert(part.front()==0xbeef&&part.back()==0xbeef);
          for(unsigned at=0;at<512;++at) {
            const unsigned r=ordinal%8*8+at/64,c=ordinal/8*64+at%64;
            uint16_t expected=0;
            if(r>=3&&r<61&&c<previous_channels)
              expected=c>=range.destination&&c-range.destination<range.count
                  ?bits(range.source+c-range.destination,r):bits(128+c,r);
            assert(part[at+1]==expected);
          }
        }
      }
    assert(tile==old_tile&&next==old_next);
    std::array<uint16_t,512> bad;bad.fill(0xbeef);const auto unchanged=bad;
    assert(!channel_placement::copy_span_part(tile.data(),next.data(),bad.data(),127,129,rows,0,{0,64}));
    assert(!channel_placement::copy_span_part(tile.data(),next.data(),bad.data(),0,128,rows,0,{0,64}));
    assert(!channel_placement::replace_part(tile.data(),next.data(),bad.data(),{0,3,2},4,rows,0,{0,64}));
    assert(!channel_placement::replace_part(tile.data(),next.data(),bad.data(),{1,0,0},4,rows,0,{0,64}));
    assert(!channel_placement::replace_part(nullptr,next.data(),bad.data(),{0,0,1},4,rows,0,{0,64}));
    assert(bad==unchanged);
  }
  namespace wire=unary_export_packet;
  using namespace unary_parameters;
  std::array<uint32_t,wire::object_words> object{};
  for(size_t half=0;half<2;++half){
    auto* h=object.data()+half*wire::half_words+wire::header_word;
    h[0]=10;h[1]=100;h[2]=800;h[4]=64;
  }
  const wire::TileShape shape{128,2048,0,1,1};
  write(object.data(),object.size(),shape,1024,{{ChannelSpan{1},127,2}});
  assert(wire::read(object.data(),0).mode==wire::Mode::ChannelSpan);
  assert(object[wire::saved_word]==1);
  const auto before=object;
  for(auto operation:{Export{ChannelSpan{0},127,2},Export{ChannelSpan{1},127,3},
                      Export{ChannelSpan{128},0,128},Export{ChannelSpan{128},127,129}}){
    bool rejected=false;try{write(object.data(),object.size(),shape,1024,{operation});}
    catch(const std::invalid_argument&){rejected=true;}assert(rejected&&object==before);
  }
  bool rejected=false;
  try{write(object.data(),object.size(),shape,3072,{{ChannelSpan{1},127,2},{LogSigmoidBackward{},0,2}});}
  catch(const std::invalid_argument&){rejected=true;}assert(rejected&&object==before);
  write(object.data(),object.size(),shape,1024,{{ChannelReplace{1,4},0,3}});
  auto record=wire::read(object.data(),0);
  assert(record.mode==wire::Mode::ChannelReplace && record.lower==1 && record.upper==4);
  assert(object[wire::saved_word]==1);
  write(object.data(),object.size(),shape,1024,{{ChannelKeep{65},0,0}});
  record=wire::read(object.data(),0);
  assert(record.mode==wire::Mode::ChannelKeep && record.channels==0 && record.upper==65);
  assert(object[wire::saved_word]==1);
  const auto keep_before=object;
  for(auto operation:{Export{ChannelReplace{2,4},0,3},Export{ChannelReplace{0,0},0,1},
                      Export{ChannelReplace{0,129},0,1},Export{ChannelKeep{0},0,0},
                      Export{ChannelKeep{128},1,0},Export{ChannelKeep{128},0,1}}) {
    bool rejected=false;try{write(object.data(),object.size(),shape,1024,{operation});}
    catch(const std::invalid_argument&){rejected=true;}assert(rejected&&object==keep_before);
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'span.cpp'
            exe=Path(directory)/'span'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-g','-fsanitize=address,undefined',
                '-fno-pie','-no-pie','-I'+str(root/'xdna_train/_native'),
                '-I'+str(root/'xdna_train/_designs'),str(cpp),'-o',str(exe)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stdout+built.stderr)
            result=subprocess.run([str(exe)],capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':
    unittest.main()
