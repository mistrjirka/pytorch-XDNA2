#include <cassert>
#include <cstdint>
#include <vector>
extern "C" void halfword_copy(const uint16_t*,uint16_t*,unsigned,unsigned,unsigned,unsigned);
int main() {
  constexpr unsigned pitch=127;
  for(unsigned first : {0u,14u,120u,1024u}) {
    constexpr unsigned rows=14;
    std::vector<uint16_t> old(rows*pitch*2),out(old.size()),input(rows*2);
    for(unsigned i=0;i<old.size();++i) old[i]=i+13;
    for(unsigned i=0;i<input.size();++i) input[i]=0x8000+i;
    halfword_copy(old.data(),out.data(),rows*pitch,0,0,4);
    halfword_copy(input.data(),out.data(),rows,first,0,pitch+4);
    for(unsigned row=0;row<rows;++row) for(unsigned word=0;word<pitch;++word) for(unsigned lane=0;lane<2;++lane) {
      const auto i=2*(row*pitch+word)+lane;
      assert(out[i]==(word==(first+row)*(first+row)%pitch?input[2*row+lane]:old[i]));
    }
  }
}
