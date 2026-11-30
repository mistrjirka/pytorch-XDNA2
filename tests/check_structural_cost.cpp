// Host-only probes of actual planner outputs. No runtime or device dependencies.
#include "dw_stream.h"
#include "window_stream.h"
#include "step_graph.h"
#include "float_loss_plan.h"
#include "loss_reduce_stream.h"
#include "float_ce_plan.h"
#include "adaptive_pool.h"
#include "bf16_mse_plan.h"
#include "scalar_fold_plan.h"
#include "image_linear.h"
#include "gradient_norm.h"
#include "dense_linear.h"
#include "dense_sample_stream.h"
#include "dense_state_ingress.h"
#include "row_copy.h"
#include <iostream>
#include <string>

static window_inputs::RowStorage rows(int64_t b,int64_t c,int64_t h,int64_t w) {
  int64_t stride=c<=64?64:128, blocks=(c+stride-1)/stride, wp=w+2;
  int64_t n=b*(h+2)*wp, block=(n+wp+1)*stride;
  return {1,wp,n,stride,block,wp+1,(wp+1)*stride,size_t(blocks*block*2)};
}
// Emit the same stream recipe keys/options consumed by the catalogue. Each
// line is one requested action, not a tile or a geometry-model streams().
static void recipe(const std::string& family, const std::string& key, const std::string& args) {
  std::cout << family << '\t' << key << '\t' << args << '\n';
}
static std::vector<dw_stream::Pass> conv_bias(int64_t b,int64_t c,int64_t h,int64_t w,bool bias,
                                                   bool affine=false) {
  const int64_t wp=w+2, groups=(b*(h+2)*wp+2047)/2048, co=(c+63)/64;
  // Native 3x3 dW with one input chunk. At wide pitches both operands
  // use the runtime's direct-row layout instead of the packed window.
  const int64_t xs=affine || wp>dw_stream::kMaxPackedWp?64:0, ds=affine?128:xs?64*co:0;
  const int64_t block=affine?(groups*2048+dw_stream::direct_tail(wp))*128:0;
  auto passes=dw_stream::describe({groups,wp,1,co,false},
                                 {dw_stream::input_rows(xs),dw_stream::input_rows(ds,block)});
  if (bias) for (auto& pass:passes) pass=dw_stream::BiasSum(c).attach(pass);
  return passes;
}
static bool streaming(const std::string& name,int64_t b,int64_t c,int64_t h,int64_t w) {
  if (name=="emit-split-max2" || name=="emit-split-max3") {
    // chain_executor::describe_split_rows/emit_split and
    // declare_max_geometry_streams/streams_max for nonresident packed rows.
    const int64_t bw=c<=64?64:128, blocks=(c+bw-1)/bw;
    const auto split=window_stream::describe({b,w+2,bw/64,h,blocks>1?4*c:0},bw);
    for (int block=0;block<blocks;++block) recipe("conv3x3w",split.key(),split.args());
    window_stream::Descriptor max;
    max.wp=w/2+2; max.groups=(b*(h/2+2)*max.wp+2047)/2048;
    max.out_rs=c>64?2*c:0; max.kernel=name=="emit-split-max2"?2:0;
    max.max=true; max.chunks=4; max.prologue=30;
    max.srcs={{1,4*c},{1,4*c},{1,4*c},{1,4*c}};
    max.classes={0,1,1,1,1};
    for (int64_t ch=0;ch<c/64;++ch) recipe("conv3x3w",max.key(),max.args());
    return true;
  }
  if (name.rfind("emit-window-",0)==0) {
    window_stream::Descriptor p;
    p.wp=w+2; p.chunks=c/64; p.in_cin=c;
    const auto pixels=b*(h+2)*p.wp;
    p.groups=(pixels+2047)/2048;
    if (name=="emit-window-dx") p.classes={0,p.chunks,0,0,0};
    else if (name=="emit-window-sum") {
      p.groups=(pixels+4095)/4096; p.in_cin=0; p.add=2;
      p.srcs={{1,c},{1,c}}; p.out_rs=128;
    }
    else if (name=="emit-window-prologue") p.prologue=1;
    else if (name=="emit-window-epilogue" || name=="emit-window-epilogue-k2") p.epilogue=c;
    else if (name=="emit-window-epilogue-k3" || name=="emit-window-epilogue-k4" ||
             name=="emit-window-epilogue-k8") {
      p.epilogue=64;
      if (name=="emit-window-epilogue-k8") {
        p.in_cin=0;
        p.srcs={{2,128},{2,128},{2,128},{2,128}};
      }
      p.epi_phases=p.admits_epi_phases();
    }
    else if (name=="emit-window-epilogue-narrow") { p.epilogue=c; p.narrow=true; p.groups=(p.groups+1)/2*2; }
    else if (name=="emit-window-stats") p.stats=true;
    else if (name=="emit-window-coef") {p.coef=1;p.in_cin=0;}
    else if (name=="emit-window-pool" || name=="emit-window-pool-k128") {
      p.pool=h; p.groups=b;
      const auto compact=b*(h/2+2)*(w/2+2);
      p.pool_compact=window_stream::compact_pool_suffix(b,h,p.wp,c,((compact+4095)/4096)*4096+198);
    }
    else if(name!="emit-window-fwd") return false;
    recipe("conv3x3w",p.key(),p.args());
    return true;
  }
  if (name=="emit-conv-dw") {
    for (const auto& [key,args]:conv_bias(b,c,h,w,false,true))
      recipe("conv3x3w_dw","dw_"+key,args);
    return true;
  }
  if (name=="emit-conv-bias" || name=="emit-conv-bias-control" ||
      name=="emit-conv-bias-co128" || name=="emit-conv-bias-co128-control") {
    for (const auto& [key,args]:conv_bias(b,c,h,w,name.find("control")==std::string::npos,
                                         name.find("co128")!=std::string::npos))
      recipe("conv3x3w_dw","dw_"+key,args);
    return true;
  }
  if (name=="emit-conv-bias-frozen" || name=="emit-conv-bias-compact") {
    const auto p = name=="emit-conv-bias-compact" ? float_loss_plan::Bf16ColumnSumStream::compact_nchw(b,c,h,w) :
        float_loss_plan::Bf16ColumnSumStream(b,c,h,w,rows(b,c,h,w));
    recipe("float_loss","float_loss_"+p.key(),p.args());
    return true;
  }
  if (name=="emit-dense-fwd" || name=="emit-dense-dx" || name=="emit-vgg-dense-fwd" || name=="emit-vgg-dense-dx") {
    const bool folded=name.rfind("emit-vgg-",0)==0, dx=name.find("dense-dx")!=std::string::npos, bias=!dx;
    const dense_linear::WeightLayout weights(c,h,folded?std::optional{pixel_columns::Layout(512,49)}:std::nullopt);
    const dense_linear::Plan p(b,weights, dx?dense_linear::Direction::InputGradient:
                                dense_linear::Direction::Forward,bias);
    const auto raster=[&](bool inverse) {
      const auto r=rows(b,512,7,7);
      return dense_linear::SampleStream::raster(b,512,7,7,p.weight.k_padded,r.wp,r.row_stride,
                                               r.block_stride,r.base,r.bytes/2,inverse,inverse);
    };
    const auto input=folded && !dx?raster(false):dense_linear::SampleStream::compact(b,dx?h:c,p.activations().channels,false);
    const auto output=folded && dx?raster(true):dense_linear::SampleStream::compact(b,dx?c:h,p.result().channels,true);
    recipe("conv3x3w",input.key(),input.args());
    const auto str=[](auto v){return std::to_string(v);};
    const auto k=str(p.weight.k_padded),o=str(p.weight.o_padded),t=str(dx),j=str(bias),v=str(h);
    // append_pack constructs these options inline (no standalone native recipe).
    const auto panel=str(p.weight.panel_channels());
    recipe("adam","adam_dense_pack_k"+k+"_o"+o+"_t"+t+"_j"+j+(bias?"_f2_v"+v:"")+"_p"+panel,
           "--dense-pack-k "+k+" --dense-pack-o "+o+" --dense-pack-transpose "+t+" --dense-pack-bias "+j+
           (bias?" --dense-pack-bias-format 2 --dense-pack-bias-values "+v:"")+" --dense-pack-panel "+panel);
    recipe("conv3x3w",p.key(),p.args());
    recipe("conv3x3w",output.key(),output.args());
  } else if (name=="emit-state-ingress" || name=="emit-vgg-state-ingress") {
    const dense_linear::WeightLayout weights(c,h,name=="emit-vgg-state-ingress"?std::optional{pixel_columns::Layout(512,49)}:std::nullopt);
    const dense_state_ingress::Recipe p{weights,dense_state_ingress::Mode::ParameterOnly};
    recipe("adam","adam_"+p.key(),p.args());
  } else if (name=="emit-fold" || name=="emit-fold-inverse" || name=="emit-fold-stride") {
    const bool inverse=name=="emit-fold-inverse";
    const auto lanes=dense_linear::round_up(c,2);
    const auto sample_stride=name=="emit-fold-stride" ? (int64_t{1}<<21) : lanes*h*w;
    const dense_linear::WeightLayout weights(c*h*w,259,pixel_columns::Layout(c,h*w));
    const dense_linear::FoldWorker p{b,c,h,w,lanes,w,sample_stride,0,b*sample_stride,
                                     weights,inverse,inverse};
    recipe("conv3x3w",p.key(),p.args());
  } else if (name=="emit-vgg-fold" || name=="emit-vgg-fold-inverse") {
    const bool inverse=name=="emit-vgg-fold-inverse";
    const auto r=rows(b,c,h,w);
    const auto t=dense_linear::SampleStream::raster(b,c,h,w,c*h*w,r.wp,r.row_stride,r.block_stride,r.base,r.bytes/2,inverse,inverse);
    recipe("conv3x3w",t.key(),t.args());
  } else if (name=="emit-dense-dw" || name=="emit-vgg-dense-dw") {
    const dense_linear::WeightLayout weights(c,h,name=="emit-vgg-dense-dw"?std::optional{pixel_columns::Layout(512,49)}:std::nullopt);
    const auto p=dw_stream::describe(dw_stream::Map1x1{b,weights.k_padded,weights.o,weights.panel_channels()},false,true);
    recipe("conv3x3w_dw","dw_"+p.first,p.second);
  } else if (name=="emit-zoo-relu") {
    const loss_reduce_stream::Plan p(b*c*h*w,loss_reduce_stream::Kind::Bf16Relu);
    recipe("float_reduce","float_reduce_"+p.key(),p.args());
  } else if (name=="emit-zoo-log" || name=="emit-zoo-log-back" || name=="emit-zoo-nll" || name=="emit-zoo-nll-back") {
    using namespace float_ce_plan;
    const bool nll=name=="emit-zoo-nll" || name=="emit-zoo-nll-back";
    const bool back=name=="emit-zoo-log-back" || name=="emit-zoo-nll-back";
    Operation op{nll?(back?Mode::NllBackward:Mode::NllForward):(back?Mode::LogSoftmaxBackward:Mode::LogSoftmax),
                 size_t(b),size_t(c),Reduction::Mean};
    op.bf16=true;
    if(nll) {
      const auto p=direct_nll(op);
      if(!p)throw std::invalid_argument("no zoo NLL recipe");
      recipe("float_ce_nll","float_ce_nll_"+p->key(),p->args());
    } else {
      const auto p=direct_log_softmax(op);
      if(!p)throw std::invalid_argument("no zoo log-softmax recipe");
      recipe("float_ce_log","float_ce_log_"+p->key(),p->args());
    }
  } else if (name=="emit-zoo-adaptive-vgg" || name=="emit-zoo-adaptive-vgg-back" ||
             name=="emit-zoo-adaptive-resnet" || name=="emit-zoo-adaptive-resnet-back") {
    const auto extent=name.find("vgg")!=std::string::npos?7:1;
    const adaptive_pool::SweepPlan p({b,c,h,w},extent,extent,name.find("-back")!=std::string::npos);
    using Raster=adaptive_pool::SweepPlan::Raster;
    const auto& src=p.source_shape(); const auto& dst=p.output_shape();
    const auto s=p.stream(Raster::rows(rows(b,c,src[2],src[3]),src),Raster::rows(rows(b,c,dst[2],dst[3]),dst),false);
    recipe("adaptive_sweep","adaptive_sweep_"+s.key(),s.args());
  } else if (name=="emit-mean") {
    const float_loss_plan::MeanStream p(b);
    recipe("float_mean","float_mean_"+p.key(),p.args());
  } else if (name=="emit-norm") {
    const loss_reduce_stream::Plan p(b*c*h*w,loss_reduce_stream::Kind::Norm);
    recipe("float_reduce","float_reduce_"+p.key(),p.args());
  } else if (name=="emit-float-elementwise") {
    const loss_reduce_stream::Plan p(b*c*h*w,loss_reduce_stream::Kind::Abs);
    recipe("float_reduce","float_reduce_"+p.key(),p.args());
  } else if (name=="emit-float-mse") {
    const loss_reduce_stream::Plan p(b*c*h*w,loss_reduce_stream::Kind::FloatMean);
    recipe("float_reduce","float_reduce_"+p.key(),p.args());
  } else if (name=="emit-bf16-mse" || name=="emit-bf16-mse-stride") {
    auto src=rows(b,c,h,w);
    if(name=="emit-bf16-mse-stride") {
      // Exact hardware boundary for a 20-bit word stride.
      src.block_stride=int64_t{1}<<21;
      src.bytes=2*src.block_stride*((c+127)/128);
    }
    const loss_reduce_stream::Rows p({b,c,h,w},src);
    recipe("float_reduce","float_reduce_"+p.key(),p.args());
  } else if (name=="emit-adaptive" || name=="emit-adaptive-float" ||
             name=="emit-adaptive-wide" || name=="emit-adaptive-float-wide") {
    const bool fp32=name=="emit-adaptive-float" || name=="emit-adaptive-float-wide";
    const auto out_w=name=="emit-adaptive-wide" || name=="emit-adaptive-float-wide"?(w+1)/2:1;
    const adaptive_pool::SweepPlan p({b,c,h,w},1,out_w,false);
    using Raster=adaptive_pool::SweepPlan::Raster;
    const auto from=fp32?Raster::nchw(p.input):Raster::rows(rows(b,c,h,w),p.input);
    const auto to=fp32?Raster::nchw(p.pooled):Raster::rows(rows(b,c,1,out_w),p.pooled);
    const auto s=p.stream(from,to,fp32);
    recipe("adaptive_sweep","adaptive_sweep_"+s.key(),s.args());
  } else if (name=="emit-bf16-add") {
    const float_loss_plan::Bf16AddStream p(b);
    recipe("float_loss","float_loss_"+p.key(),p.args());
  } else if (name=="emit-ce" || name=="emit-float-ce") {
    const auto p=float_ce_plan::direct_log_softmax({float_ce_plan::Mode::LogSoftmax,size_t(b*h*w),size_t(c)});
    if (!p) throw std::invalid_argument("no direct log-softmax recipe");
    recipe("float_ce_log","float_ce_log_"+p->key(),p->args());
  } else if (name=="emit-copy-cat" || name=="emit-copy-lab-flat-cat") {
    const bool lab=name=="emit-copy-lab-flat-cat";
    std::string fields="cat,"+std::to_string(b)+(lab?","+std::to_string(2*(c+h+w))+",0,"+std::to_string(2*c)+","+
        std::to_string(2*h)+","+std::to_string(2*w):",256,0,32,32,32,32,32,32,32,32");
    recipe("copy","copy_rowcopy_"+parameter_matrix::compact_key(fields),"--row-copy "+fields);
  } else if (name=="emit-copy-odd-cat") {
    const auto half=[&](std::string fields) {
      auto key=fields;
      std::replace(key.begin(),key.end(),',','_');
      recipe("halfword_copy","halfword_copy_"+key,"--halfword-copy "+fields);
    };
    const auto sizes=std::to_string(16*b);
    for (int64_t p=0;p<2;++p) {
      const auto count=std::to_string((b+1-p)/2);
      half(std::to_string(3*p)+","+std::to_string(8*p)+",2,"+std::to_string(6*b)+","+sizes+","+count+",6,16");
      half(std::to_string(1+5*p)+","+std::to_string(4+8*p)+",4,"+std::to_string(10*b)+","+sizes+","+count+",10,16");
    }
    half("q,2,0,2,"+std::to_string(b)+",1,1,1,3,5,8,"+std::to_string(6*b)+","+std::to_string(10*b)+","+sizes);
  } else if (name=="emit-copy-virtual-odd-cat") {
    // Compact [B,3] plus a [B,2,1,1] stamped virtual raster. The final
    // lane of each even row pairs with lane zero of the following row.
    const auto half=[&](bool left_virtual,bool right_virtual,int64_t x,int64_t y,int64_t dst) {
      const auto src=[b](bool virt){return virt?((b-1)*576+2)/2:b*3/2;};
      std::string fields="a";
      for(auto v:{src(left_virtual),src(right_virtual),b*5/2,x,y,dst,b/2,
                  int64_t(left_virtual?1152:6),int64_t(right_virtual?1152:6),int64_t(5),
                  int64_t(1),int64_t(2),int64_t(2),int64_t(1)})fields+=","+std::to_string(v);
      auto key=fields;
      std::replace(key.begin(),key.end(),',','_');
      recipe("halfword_copy","halfword_copy_"+key,"--halfword-copy "+fields);
    };
    half(false,false,0,1,0);
    half(false,true,2,0,1);
    half(true,false,1,3,2);
    half(false,false,4,5,3);
    half(true,true,576,577,4);
  } else if (name=="emit-copy-rank5") {
    auto fields="a,"+std::to_string(b*108)+","+std::to_string(b*108)+","+std::to_string(b*96)+
        ",0,4,0,"+std::to_string(b)+",216,216,96,2,100,100,48,3,32,32,16,4,1,1,4,4,8,8,1";
    auto key=fields;
    std::replace(key.begin(),key.end(),',','_');
    recipe("halfword_copy","halfword_copy_"+key,"--halfword-copy "+fields);
  } else if (name=="emit-copy-nchw") {
    const auto wp=w+2, logical=b*(h+2)*wp;
    const int64_t window=wp<=66 ? 198 : std::max(2*wp+66,wp+199);
    const auto rows=((logical+4095)/4096)*4096+window+wp+1;
    const auto sample=(h+2)*wp;
    constexpr int64_t step=(int64_t{1}<<20)*4;
    const int64_t wave=std::max(c*h*w*2,sample*256)>=step ? (c*h*w%2 ? 2 : 1) : b;
    for (int64_t plane=0;plane<c;plane+=128) for(int64_t first=0;first<b;first+=wave) {
      const auto n=std::min(wave,b-first);
      const auto extent=n*sample+(first+n==b?rows-logical:0);
      auto fields="n,"+std::to_string(n)+","+std::to_string(c)+","+std::to_string(h)+","+
          std::to_string(w)+","+std::to_string(plane)+","+std::to_string(extent);
      auto key=fields;
      std::replace(key.begin(),key.end(),',','_');
      recipe("halfword_copy","halfword_copy_"+key,"--halfword-copy "+fields);
    }
  } else if (name=="emit-copy-separated") {
    const auto bytes=std::to_string(b*64);
    auto fields="p,0,0,"+std::to_string(b)+",16,"+std::to_string(b)+",1,2,32,"+bytes+","+bytes;
    auto key=fields;
    std::replace(key.begin(),key.end(),',','_');
    recipe("halfword_copy","halfword_copy_"+key,"--halfword-copy "+fields);
  } else if (name=="emit-copy-permute") {
    // Materialize a transpose of the two outer axes without separating a BF16 word.
    const auto bytes=std::to_string(b*5*32);
    auto fields=bytes+","+bytes+"xp0,0,8,4,4,5,"+std::to_string(b*32)+",32,"+
        std::to_string(b)+",32,160";
    recipe("copy","copy_rowcopy_"+parameter_matrix::compact_key(fields),"--row-copy "+fields);
  } else if (name=="emit-copy-raster" || name=="emit-copy-cat-plane") {
    const bool cross=name=="emit-copy-cat-plane";
    std::string fields="r,"+std::to_string((b+1)*32)+","+std::to_string(b*32)+",8,32,";
    fields+=cross?"128,7,128,126,1,2,128,0,3,2,7":"0,0,64,0,1,3,0,0,0,0,4";
    auto key=fields;
    std::replace(key.begin(),key.end(),',','_');
    recipe("halfword_copy","halfword_copy_"+key,"--halfword-copy "+fields);
  } else if (name=="emit-copy-narrow" || name=="emit-copy-strided") {
    const bool narrow=name=="emit-copy-narrow";
    const int64_t so=narrow?0:1, to=narrow?1:0, width=narrow?3:7, ss=narrow?64:16, ts=narrow?128:24;
    auto fields=std::to_string(so)+","+std::to_string(to)+","+std::to_string(width)+","+
        std::to_string(2*b*ss)+","+std::to_string(2*b*ts)+","+std::to_string(b)+","+
        std::to_string(ss)+","+std::to_string(ts);
    auto key=fields;
    std::replace(key.begin(),key.end(),',','_');
    recipe("halfword_copy","halfword_copy_"+key,"--halfword-copy "+fields);
  } else if (name=="emit-copy-irregular") {
    auto fields="s,"+std::to_string(b)+","+std::to_string(c);
    auto key=fields;
    std::replace(key.begin(),key.end(),',','_');
    recipe("halfword_copy","halfword_copy_"+key,"--halfword-copy "+fields);
  } else if (name=="emit-copy") {
    const size_t span=b*c*4;
    row_copy::Plan p{span,span,{}};
    p.add(0,0,c*4,b,c*4,c*4);
    const auto bound=row_copy::bind_window(p);
    recipe("copy","copy_"+bound.plan.copy_key(),bound.plan.copy_args());
  } else return false;
  return true;
}

int main(int argc,char** argv) {
  if(argc!=6)return 2;
  const std::string name=argv[1];
  int64_t b=std::stoll(argv[2]),c=std::stoll(argv[3]),h=std::stoll(argv[4]),w=std::stoll(argv[5]);
  try {
    if (streaming(name,b,c,h,w)) return 0;
    size_t n=0;
    if(name=="conv-bias") n=conv_bias(b,c,h,w,true).size();
    else if(name=="conv-bias-frozen") { (void)float_loss_plan::Bf16ColumnSumStream(b,c,h,w,rows(b,c,h,w)); n=1; }
    else if(name=="conv-bias-linear") { (void)dw_stream::describe(dw_stream::Map1x1{b,c,h},false,true); n=1; }
    else if(name=="bf16-mse") {
      bf16_mse_plan::Operation op{{b,c,h,w},false,{}};
      auto plan=bf16_mse_plan::make(op,rows(b,c,h,w),std::nullopt);
      for(const auto& stage:plan.stages)n+=stage.reads.size()+2;
    } else if(name=="float-mse") {
      auto chunks=float_loss_plan::mse(size_t(b*c*h*w),float_loss_plan::Reduction::Mean,false);
      auto batches=float_loss_plan::batch_all(chunks);
      if(batches.size()!=1)throw std::invalid_argument("Float loss lost its single folded batch");
      for(const auto& batch:batches) {
        n+=batch.reads.size()+bool(batch.write)+bool(batch.write_aux)+batch.count;
        for(size_t k=0;k<batch.count;++k)n+=chunks[batch.first+k].carry;
      }
    }
    else if(name=="float-elementwise") {
      float_loss_plan::Operation op{float_loss_plan::Mode::Abs};op.count=size_t(b*c*h*w);op.flat=true;op.arguments={0};op.scalar_inputs={false};
      auto ebatches=float_loss_plan::batch_all(float_loss_plan::elementwise(op));
      if(ebatches.size()!=1)throw std::invalid_argument("Float loss lost its single folded batch");
      for(const auto& batch:ebatches)
        n+=batch.reads.size()+1+bool(batch.write)+bool(batch.write_aux);
    } else if(name=="float-ce") {
      for(const auto& chunk:float_ce_plan::chunks({float_ce_plan::Mode::LogSoftmax,size_t(b*h*w),size_t(c)}))
        n+=chunk.reads.size()+1+chunk.writes.size();
    }
    else if(name=="adaptive") {
      // Production lowers one sweep stream per op; the kWindow chunk fan-out is deleted.
      adaptive_pool::SweepPlan p({b,c,h,w},1,1,false); (void)p; n=1;
    } else if(name=="adaptive-float") {
      adaptive_pool::SweepPlan p({b,c,h,w},1,1,false); (void)p; n=1;
    } else if(name=="scalar-fold") {
      for(const auto& stage:scalar_fold_plan::make({scalar_fold_plan::Kind::Divide,true,4,{}},4))n+=stage.reads.size()+2;
    }
    else if(name=="norm") {
      for(const auto& level:gradient_norm::levels(b*c*h*w,0))n+=level.windows().size();
    } else if(name=="pool") n=size_t((w+63)/64)*size_t((c+127)/128);
    else if(name=="pool-backward") n=size_t((w+63)/64);
    else if(name=="dw") {
      const auto cin=(c+63)/64, groups=(b*(h+2)*(w+2)+2047)/2048;
      n=dw_stream::describe({groups,w+2,cin,1,false},{dw_stream::DirectRows{cin*64},dw_stream::PackedRows{}}).size();
    } else if(name=="linear-fwd" || name=="linear-dx" || name=="linear-dw") {
      auto d=name=="linear-fwd"?image_linear::Direction::Forward:name=="linear-dx"?image_linear::Direction::InputGradient:image_linear::Direction::WeightGradient;
      image_linear::Plan p({{b,c,h,w},4096},d);p.tiles([&](const auto&){++n;});
    } else return 2;
    std::cout<<n<<'\n';
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 3; }
}
