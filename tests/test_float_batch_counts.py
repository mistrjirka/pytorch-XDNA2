"""Host-only row-copy key census for the captured model loss and BN routes."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''
#include "float_loss_plan.h"
#include "float_ce_plan.h"
#include "bn_tracked_plan.h"
#include <cassert>
#include <iostream>
#include <set>
using namespace float_loss_plan;
struct Counts {
 std::set<std::string> before,after;
 size_t streams_before=0,streams_after=0;
 void loss(const std::vector<Chunk>& chunks) {
  row_copy::Plan carry{output_bytes,input_bytes,{}};carry.add(0,carry_offset,4,1,4,4);
  for(const auto& c:chunks) {
   for(const auto& p:c.reads){before.insert(p.key());++streams_before;}
   if(c.carry){before.insert(carry.key());++streams_before;}
   if(!c.write.copies.empty()){before.insert(c.write.key());++streams_before;}
   if(c.write_aux){before.insert(c.write_aux->key());++streams_before;}
  }
  for(const auto& b:batch_all(chunks)) {
   for(const auto& p:b.reads){after.insert(p.plan.key());++streams_after;}
   for(size_t i=0;i<b.count;++i)if(chunks[b.first+i].carry){after.insert(carry.key());++streams_after;}
   if(b.write){after.insert(b.write->plan.key());++streams_after;}
   if(b.write_aux){after.insert(b.write_aux->plan.key());++streams_after;}
  }
 }
 void ce(const std::vector<float_ce_plan::Chunk>& chunks) {
  for(const auto& c:chunks) {
   for(const auto& r:c.reads){before.insert(r.plan.key());after.insert(row_copy::bind_window(r.plan).plan.key());++streams_before;++streams_after;}
   for(const auto& w:c.writes){before.insert(w.plan.key());after.insert(row_copy::bind_window(w.plan).plan.key());++streams_before;++streams_after;}
  }
 }
 void bn(size_t channels) {
  auto p=bn_tracked_plan::make(channels,128,size_t(2048+64)*128*2,100,0x3dcd);
  assert(p.tasks==channels/2 && p.key()=="n"+std::to_string(channels/2));
  assert(p.args()=="--tasks "+std::to_string(channels/2));
  for(const auto* copy:{&p.statistics,&p.mean,&p.variance,&p.mean_result,&p.variance_result}) {
   before.insert(copy->key());after.insert(copy->key());++streams_before;++streams_after;
  }
 }
 void emit(const char* name)const {std::cout<<name<<" keys "<<before.size()<<" -> "<<after.size()<<" copy_streams "<<streams_before<<" -> "<<streams_after<<'\n';}
};
window_inputs::RowStorage rows(int64_t b,int64_t h,int64_t w) {
 const int64_t wp=w+2,n=b*(h+2)*wp;return {1,wp,n,128,0,0,0,size_t(n*128*2)};
}
void event(Counts& counts,Mode mode,size_t count,std::initializer_list<bool> scalars) {
 Operation op{};op.mode=mode;op.count=count;size_t i=0;
 for(bool scalar:scalars){op.arguments.push_back(i++);op.scalar_inputs.push_back(scalar);}
 counts.loss(elementwise(op));
}
int main(){
 Counts style;const size_t s=40*3*36*36;
 style.loss(cast({40,3,36,36},rows(40,36,36),true));style.loss(widen_flat(s));
 event(style,Mode::Sub,s,{false,false});event(style,Mode::Abs,s,{false});event(style,Mode::Mean,s,{false});
 event(style,Mode::Fill,1,{});event(style,Mode::DivCount,s,{true});event(style,Mode::Sign,s,{false});event(style,Mode::Mul,s,{false,false});
 style.loss(cast({40,3,36,36},rows(40,36,36),false));style.bn(64);style.bn(128);style.emit("style_net");
 Counts unet;const size_t u=8*96*96;
 unet.loss(cast({8,1,96,96},rows(8,96,96),true));unet.loss(widen_flat(u));
 event(unet,Mode::LogSigmoid,u,{false});event(unet,Mode::Fill,u,{});event(unet,Mode::Sub,u,{false,false});
 event(unet,Mode::Mul,u,{false,false});event(unet,Mode::Mean,u,{false});event(unet,Mode::Fill,1,{});
 event(unet,Mode::Sigmoid,u,{false});event(unet,Mode::Mul,u,{false,true});event(unet,Mode::DivCount,u,{false});
 unet.loss(cast({8,1,96,96},rows(8,96,96),false));unet.bn(64);unet.bn(128);unet.emit("unet");
 Counts resnet;resnet.loss(widen_flat(32*100));resnet.loss(narrow_flat(32*100));
 for(auto mode:{float_ce_plan::Mode::LogSoftmax,float_ce_plan::Mode::LogSoftmaxBackward,float_ce_plan::Mode::NllForward,float_ce_plan::Mode::NllBackward})
  resnet.ce(float_ce_plan::chunks({mode,32,100,float_ce_plan::Reduction::Mean}));
 resnet.bn(64);resnet.bn(128);resnet.emit("resnet18");
 assert(style.after.size()<100 && unet.after.size()<100 && resnet.after.size()<100);
}
'''


class FloatBatchCounts(unittest.TestCase):
    def test_model_loss_and_bn_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'counts.cc'
            binary = Path(tmp) / 'counts'
            source.write_text(SOURCE)
            subprocess.run(['g++', '-std=c++20', '-O2', '-Wno-deprecated-declarations', '-I',
                            str(ROOT / 'xdna_train/_native'), str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
