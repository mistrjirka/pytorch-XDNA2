// The focused fixture's inputs are explicit host-boundary tensors on B8/H8/W8.
// Reuse the real descriptor factories instead of guessing key suffixes.
#include "window_stream.h"
#include "conv_input_geometry.h"
#include "adam_layout.h"
#include "dw_stream.h"
#include <iostream>
#include <sstream>

void emit_descriptor(const window_stream::Descriptor& d) {
  std::cout<<d.key()<<'\t'<<d.args()<<'\t';
  const auto fields=d.selectors();
  for(size_t i=0;i<fields.size();++i)std::cout<<program_stream::kWindowFields[i]<<'='<<fields[i]<<',';
  std::cout<<'\n';
}

void four_streams(int64_t cin,int64_t cout,bool transposed) {
  using namespace window_stream;
  const auto pad=[](int64_t c){return window_inputs::padded_channels(c);};
  const auto emit=emit_descriptor;
  const auto matrix=[&](int64_t wp,MatrixOperands operands,bool epilogue,int64_t kernel=0) {
    program_stream::WindowSelectors fields{};
    fields[program_stream::selector_index("prologue")]=operands.prologue;
    fields[program_stream::selector_index("epilogue")]=epilogue?64:0;
    MatrixRows recipe{2,wp,true,program_stream::window_features(fields)};
    operands.kernel=kernel;
    return describe(recipe,std::move(operands),epilogue?std::optional<window_inputs::EpilogueLayout>{{64,0}}:std::nullopt);
  };
  InputLayouts layouts{};
  if(!transposed) {
    // Same split admission as declare_auxiliary, with this fixture's B8/H8/W8.
    if((8*4*4*std::min<int64_t>(pad(cin),128))%256) throw std::runtime_error("fixture needs a phase-run recipe");
    emit(describe(Split{8,10,pad(cin)/64,8},pad(cin)));
    const int64_t n=pad(cin)/64;
    emit(matrix(6,{4*n+1,SourceRows{{{n,4*pad(cin)},{1,64},{3*n,4*pad(cin)}}},
                   std::array<int64_t,5>{0,n+1,n,n,n},30,0},false,4));
    program_stream::WindowSelectors fields{};fields[program_stream::selector_index("prologue")]=16;
    TapRows phase{{2,6,true,program_stream::window_features(fields)}, {InputRows{0,pad(cout)/64,4}},16,0};
    layouts[0]={pad(cout),1};emit(describe(phase,layouts));
    Descriptor merge;merge.groups=8;merge.wp=10;merge.chunks=pad(cin)/64;merge.merge=8;emit(merge);
    emit(matrix(10,{pad(cin)/64,DirectRows{pad(cin)},std::array<int64_t,5>{0,pad(cin)/64,0,0,0},2,0},true));
  } else {
    program_stream::WindowSelectors fields{};fields[program_stream::selector_index("prologue")]=16;
    TapRows forward{{2,10,true,program_stream::window_features(fields)},
                     {FixedRows{1,64,0},InputRows{0,pad(cin)/64,4}},16,4};
    layouts[0]={pad(cin),1};emit(describe(forward,layouts));
    Descriptor merge;merge.groups=8;merge.wp=18;merge.chunks=pad(cout)/64;merge.merge=16;emit(merge);
    emit(describe(Split{8,18,pad(cout)/64,16},pad(cout)));
    const int64_t n=pad(cout)/64;
    emit(matrix(10,{4*n,DirectRows{4*pad(cout)},std::array<int64_t,5>{0,n,n,n,n},30,0},false,4));
  }
}

int main(int argc,char** argv) {
  if(argc>1 && std::string(argv[1])=="flat-state-context") {
    const auto state=adam_layout::flat_layout(adam_layout::flat_chunks(39*adam_layout::kChunk));
    std::cout<<"adam\tadam:"<<state.key<<'\t'<<state.args<<'\n';
    for(int chunks:{38,1})
      std::cout<<"adam\tadam:param_n"<<chunks<<"\t--parameter-chunks "<<chunks<<'\n';
    return 0;
  }
  if(argc>1 && std::string(argv[1])=="state-gradient-input") {
    for(const auto& recipe:{dw_stream::Recipe{1,10,2,2,false},dw_stream::Recipe{1,6,8,2,true}})
      for(const auto& pass:dw_stream::describe(recipe,{dw_stream::PackedRows{},dw_stream::PackedRows{}})) {
        const auto native=dw_stream::state_pass(pass,true);
        std::cout<<"conv3x3w_dw\tdw:"<<native.key<<'\t'<<native.args<<'\n';
      }
    const auto state=adam_layout::initial_state_layout(128,128,{1,2,2,4});
    std::cout<<"adam\tadam:"<<state.key<<'\t'<<state.args<<'\n';
    for(const auto& mode:{std::string("_G0"),std::string("_P_G0"),std::string("_G1"),std::string("_P_G1")})
      std::cout<<"adam\tadam:"<<state.key<<mode<<'\t'<<state.args
               <<(mode.find("_P")==0?" --copy-p 1":"")<<" --copy-g 1 --g-s2 "<<(mode.back()=='1'?1:0)<<'\n';
    return 0;
  }
  if(argc>1 && std::string(argv[1])=="state-context") {
    const auto state=adam_layout::initial_state_layout(128,128,{1,2,2,4});
    std::cout<<"adam\tadam:"<<state.key<<'\t'<<state.args<<'\n';
    std::cout<<"adam\tadam:"<<state.key<<"_P\t"<<state.args<<" --copy-p 1\n";
    return 0;
  }
  if(argc>1 && std::string(argv[1])=="state-snapshot") {
    for(const auto& pass:dw_stream::describe({1,10,2,2,false},{dw_stream::PackedRows{},dw_stream::PackedRows{}})) {
      const auto snapshot=dw_stream::state_pass(pass,true);
      std::cout<<"conv3x3w_dw\tdw:"<<snapshot.key<<'\t'<<snapshot.args<<'\n';
    }
    const auto state=adam_layout::initial_state_layout(128,128,{1,2,2,4});
    std::cout<<"adam\tadam:"<<state.key<<'\t'<<state.args<<'\n';
    return 0;
  }
  if(argc>1 && std::string(argv[1])=="composites") {
    int64_t cin,cout,kernel;std::string parts;
    while(std::cin>>cin>>cout>>kernel>>parts) {
      std::istringstream input(parts);std::string part;
      std::vector<std::pair<int64_t,int64_t>> sources;
      int64_t chunks=0,logical=0;
      while(std::getline(input,part,'x')) {
        const int64_t count=std::stoll(part),padded=window_inputs::padded_channels(count);
        sources.emplace_back(padded/64,padded);chunks+=padded/64;logical+=count;
      }
      if(logical!=cin)throw std::invalid_argument("fixture parts differ from weight channels");
      program_stream::WindowSelectors fields{};fields[program_stream::selector_index("prologue")]=kernel==1?2:1;
      window_stream::MatrixRows recipe{cout<=64?2:1,10,cout<=64,program_stream::window_features(fields)};
      window_stream::MatrixOperands operands{chunks,window_stream::SourceRows{std::move(sources)},std::nullopt,kernel==1?2:1,0};
      if(kernel==1)operands.classes=std::array<int64_t,5>{0,chunks,0,0,0};
      emit_descriptor(window_stream::describe(recipe,std::move(operands)));
      if(kernel==3 && cin%128==0 && cout%128==0) {
        const auto state=adam_layout::initial_state_layout(cin,cout,{1,2,2,4});
        std::cout<<"adam:"<<state.key<<'\t'<<state.args<<"\t\n";
      }
    }
    return 0;
  }
  if(argc>1 && std::string(argv[1])=="four") {
    int64_t cin,cout,kernel;
    while(std::cin>>cin>>cout>>kernel) {four_streams(cin,cout,false);four_streams(cin,cout,true);}
    return 0;
  }
  const bool linear=argc>1 && std::string(argv[1])=="linear";
  const bool projected=argc>1 && !linear;
  int64_t cin,cout,kernel;
  while(std::cin>>cin>>cout>>kernel) {
    int64_t stride=1,padding=kernel/2;
    int64_t matrix_cin=cin,matrix_kernel=kernel,wp=linear?3:10;
    if(projected) {
      if(!(std::cin>>stride>>padding)) return 1;
      const auto plan=conv_input_geometry::plan({8,cin,8,8},{cout,cin,kernel,kernel},
          {stride,stride},{padding,padding},true);
      matrix_cin=plan.input[1];matrix_kernel=plan.weight[2];wp=plan.input[3]+2;
    }
    const auto pad=[](int64_t c){return window_inputs::padded_channels(c);};
    const auto width=[&](int64_t c){return pad(c)<=64?int64_t(64):int64_t(128);};
    const auto blocks=[&](int64_t c){return (pad(c)+127)/128;};
    window_stream::InputLayouts inputs{};
    // HostInputs::rows writes one full padded row, not producer-style
    //128-channel blocks. Backward still names one source view per block.
    inputs[0]={pad(matrix_cin),1};
    window_stream::Convolution forward(cout<=64?2:1,wp,pad(matrix_cin),cout<=64,false,matrix_kernel==1,false);
    const auto f=window_stream::describe(forward,inputs);
    program_stream::WindowSelectors fields{};
    fields[program_stream::selector_index("prologue")]=1;
    window_stream::MatrixRows backward(cin<=64?2:1,linear?3:10,cin<=64,program_stream::window_features(fields));
    window_inputs::Inputs sources;
    for(int64_t b=0;b<blocks(cout);++b)
      sources.push_back({window_inputs::TensorRows{size_t(b),b},width(cout)/64,pad(cout),window_inputs::Weights::Dense,true});
    const auto d=window_stream::describe(backward,window_stream::matrix_operands(window_inputs::layout(sources)));
    emit_descriptor(f);
    if(!projected)emit_descriptor(d);
    if(linear) {
      const dw_stream::Recipe recipe{1,3,(cin+63)/64,(cout+63)/64,false};
      for(const auto& pass:dw_stream::describe(recipe,{dw_stream::PackedRows{},dw_stream::PackedRows{}})) {
        const auto flat=dw_stream::FlatGradient(cin,cout,dw_stream::CenterFlat{}).pass(pass);
        std::cout<<"dw:"<<flat.key<<'\t'<<flat.args<<"\t\n";
      }
    }
  }
}
