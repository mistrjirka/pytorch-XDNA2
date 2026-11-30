// Focused descriptors come from the same primitive/packing factories as execution.
#include "pixel_linear.h"
#include "parameter_pack_layout.h"
#include <iostream>

void emit(const window_stream::Descriptor& descriptor) {
  std::cout<<"conv3x3w\t"<<descriptor.key()<<'\t'<<descriptor.args()<<'\t';
  const auto fields=descriptor.selectors();
  for(size_t i=0;i<fields.size();++i) std::cout<<program_stream::kWindowFields[i]<<'='<<fields[i]<<',';
  std::cout<<'\n';
}
int main() {
  int64_t channels,height,width,batch,outputs;
  while(std::cin>>channels>>height>>width>>batch>>outputs) {
    const pixel_columns::Layout columns(channels,height*width);
    const int64_t physical=columns.physical_columns(),logical=columns.logical_columns();
    const auto pad=[](int64_t c){return window_inputs::padded_channels(c);};
    const auto band=[&](int64_t c){return std::min<int64_t>(128,pad(c));};
    const int64_t wp=width+2,gs=(batch*(height+2)*wp+4095)/4096;
    window_stream::InputLayouts inputs{};inputs[0]=inputs[1]={band(channels),1};
    emit(window_stream::describe(window_stream::Sum(gs,wp,band(channels),int64_t(1)<<8),inputs));
    const auto fold=[&](int64_t count,int64_t h,int64_t w,int64_t source,int64_t target) {
      for(int64_t first=0;first<pixel_columns::padded_channels(count);first+=128) {
        const int64_t chunks=std::min<int64_t>(128,pixel_columns::padded_channels(count)-first)/64;
        emit(window_stream::describe(window_stream::FoldPixels{{batch,h,w,chunks,target}},source));
      }
    };
    fold(channels,height,width,band(channels),physical);
    for(bool transpose:{false,true}) {
      pixel_linear::Matrix matrix({outputs,logical,1,1},columns,
          transpose?pixel_linear::Direction::Transpose:pixel_linear::Direction::Forward);
      const int64_t groups=(batch*9+2047)/2048;
      const int64_t selected=matrix.output_channels()<=64?(groups+1)/2*2:groups;
      inputs={};inputs[0]={transpose?pad(outputs):physical,1};
      emit(window_stream::describe(matrix.recipe(selected,3),inputs));
    }
    fold(physical,1,1,band(physical),physical);
    for(int64_t first=0;first<pixel_columns::padded_channels(channels);first+=128) {
      const int64_t chunks=std::min<int64_t>(128,pixel_columns::padded_channels(channels)-first)/64;
      emit(window_stream::describe(window_stream::UnfoldPixels{{batch,height,width,chunks,band(channels)},channels},physical));
    }
    const dw_stream::FlatGradient gradient(logical,outputs,dw_stream::PixelFlat{columns});
    const dw_stream::Recipe dw{(batch*9+2047)/2048,3,physical/64,(outputs+63)/64,false};
    for(const auto& pass:dw_stream::describe(dw,{dw_stream::DirectRows{physical},dw_stream::PackedRows{}})) {
      const auto output=gradient.pass(pass);
      std::cout<<"conv3x3w_dw\tdw:"<<output.key<<'\t'<<output.args<<"\t\n";
    }
    const auto state=adam_layout::flat_layout(adam_layout::flat_chunks(logical*outputs));
    std::cout<<"adam\tadam:"<<state.key<<'\t'<<state.args<<"\t\n";
    for(bool transpose:{false,true}) {
      const auto pack=parameter_pack::layout({logical,outputs,1},transpose,10,0,{1,2,2,4},
          parameter_matrix::PixelColumns{columns});
      for(int64_t first=0;first<pack.tiles;first+=32) {
        const auto count=std::min<int64_t>(32,pack.tiles-first);
        std::cout<<"parameter_pack\tparameter_pack:"<<pack.key(first,count)<<'\t'<<pack.args(first,count)<<"\t\n";
      }
    }
  }
}
