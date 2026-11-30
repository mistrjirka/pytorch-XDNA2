#include "window_exports.h"
#include <cstring>
#include <exception>

// Hardware fixture only. Keep the packet encoding identical to graph callers.
extern "C" int log_sigmoid_saved_packet(uint32_t* object,int channels,int stride,int buffer_stride) {
  try {
    window_stream::Descriptor stream;
    stream.groups=2;stream.wp=8;stream.chunks=channels<=64?1:2;
    stream.mat=true;stream.in_cin=stream.chunks*64;
    stream.exports=1;stream.log_sigmoid_backward=true;
    stream.saved=stride;stream.saved_buffer=buffer_stride;
    window_exports::write_packet(object,stream,{8,6,4096},uint32_t(channels),
                                  {{unary_parameters::LogSigmoidBackward{},0,uint32_t(channels)}});
    return 0;
  } catch(const std::exception&) {return 1;}
}
