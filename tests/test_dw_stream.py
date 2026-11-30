"""Job-free dW recipes preserve compiler keys, pass order and output layouts."""
import ast
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from program_catalogue import catalogue


class DwStreamTest(unittest.TestCase):
    def test_pixel_inverse_projection_and_compiler_codecs(self):
        compiler=shutil.which(os.environ.get('CXX','c++'))
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        source=r'''
#include "dw_stream.h"
#include <cassert>
#include <iostream>
int main(){
  for(const auto dimensions:std::vector<std::pair<int64_t,int64_t>>{{3,6},{65,4},{128,16}}){
    pixel_columns::Layout columns(dimensions.first,dimensions.second);
    dw_stream::FlatGradient gradient(columns.logical_columns(),4,dw_stream::PixelFlat{columns});
    dw_stream::Plan plan;plan.cin=columns.physical_columns();plan.cout=4;
    plan.chunks=(plan.cin+63)/64;plan.cochunks=1;
    gradient.validate(plan);assert(gradient.values()==columns.logical_columns()*4 && gradient.kernel()==1);
    --plan.cin;assert(!gradient.matches(plan));++plan.cin;
    assert(!gradient.same(dw_stream::FlatGradient(columns.logical_columns(),4,dw_stream::CenterFlat{})));
    const auto passes=dw_stream::describe({1,3,plan.chunks,1,false},{dw_stream::PackedRows{},dw_stream::PackedRows{}});
    for(size_t ci=0;ci<passes.size();++ci){
      const auto flat=gradient.pass(passes[ci]),raw=gradient.raw_pass(ci,0);
      std::cout<<flat.key<<'\t'<<flat.args<<'\t'<<raw.key<<'\t'<<raw.args<<'\n';
    }
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'pixels.cpp',Path(directory)/'pixels'
            cpp.write_text(source)
            subprocess.run([compiler,'-std=c++17','-O1','-I',str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],
                           check=True,capture_output=True,text=True)
            result=subprocess.run([str(binary)],check=True,capture_output=True,text=True)
        tree=ast.parse((root/'xdna_train/_designs/conv3x3w_dw.py').read_text())
        fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='stream_key')
        namespace={}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'actual dW key','exec'),namespace)
        from dw_flat_output import FlatOutput
        from raw_flat_copy import RawFlatCopy
        for line in result.stdout.splitlines():
            key,args,raw_key,raw_args=line.split('\t')
            def options(command):
                tokens=shlex.split(command)
                return {name.removeprefix('--').replace('-','_'):int(value) for name,value in zip(tokens[::2],tokens[1::2],strict=True)}
            parsed=options(args)
            original={name.removeprefix('flat_'):value for name,value in parsed.items() if name.startswith('flat_')}
            original['input_channels']=original.pop('cin');original['output_channels']=original.pop('cout')
            base={name:value for name,value in parsed.items() if not name.startswith('flat_')}
            self.assertEqual(key,FlatOutput(**original).key(namespace['stream_key'](**base)))
            raw={name.removeprefix('raw_'):value for name,value in options(raw_args).items()}
            self.assertEqual(raw_key,RawFlatCopy(**raw).key.removeprefix('adam_'))

    def test_actual_adapter_and_compiler_keys_without_jobs_or_state(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "xdna_train/_designs/conv3x3w_dw.py").read_text())
        key_function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "stream_key")
        namespace = {}
        exec(compile(ast.Module(body=[key_function], type_ignores=[]), "dw_compiler_key", "exec"), namespace)
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        start = native.index("  static void describe_passes(Conv3x3wDwPlan& p)")
        adapter = native[start:native.index("  std::optional<Conv3x3wDwPlan> plan(", start)]
        strip_start = native.index("struct Conv3x3wStrips {")
        strip_stop = native.index("// What a conv pack reads", strip_start)
        strips = native[strip_start:strip_stop]
        limits = "\n".join(line for line in native.splitlines()
                           if line.startswith("constexpr int64_t kConv3x3wMaxWidth =")
                           or line.startswith("constexpr int64_t kConv3x3wMaxStrip ="))
        source = r'''
#include "dw_stream.h"
#include "dw_execution.h"
#include <cassert>
#include <iostream>
#include <type_traits>
LIMITS
STRIPS
using Conv3x3wDwPlan=dw_stream::Plan;
struct Runtime {
ADAPTER
};
int main(){
  program_stream::Catalogue c;
SETUP
  c.validate();
  static_assert(!std::is_default_constructible_v<dw_stream::Recipe>);
  static_assert(!std::is_default_constructible_v<dw_stream::DirectRows>);
  static_assert(!std::is_default_constructible_v<dw_stream::Inputs>);
  static_assert(!std::is_default_constructible_v<dw_stream::FlatGradient>);
  for(const auto shape:std::vector<std::pair<int64_t,int64_t>>{{3,64},{195,64},{65,129}}){
    auto geometry=dw_stream::geometry({8,shape.first,8,8},{8,shape.second,8,8},{shape.second,shape.first,3,3},false,
                                      [](int64_t width){return conv3x3w_strips(width);});assert(geometry);
    const dw_stream::FlatGradient flat(shape.first,shape.second);flat.validate(*geometry);
    Runtime::describe_passes(*geometry);
    for(const auto& pass:geometry->passes){
      const auto output=flat.pass(pass);
      assert(output.key==pass.first+"_F"+std::to_string(shape.first)+"x"+std::to_string(shape.second));
      assert(output.args==pass.second+" --flat-cin "+std::to_string(shape.first)+" --flat-cout "+std::to_string(shape.second));
    }
    geometry->stride2=true;bool rejected=false;try{flat.validate(*geometry);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
  }
  static_assert(!std::is_convertible_v<dw_stream::StatePass,dw_stream::Pass>);
  for(int64_t stride:{-1,0}){
    bool rejected=false;try{dw_stream::DirectRows rows{stride};}
    catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  for(auto values:std::vector<std::array<int64_t,5>>{{0,18,2,2,0},{1,0,2,2,0},{1,18,0,2,0},{1,18,2,0,0},{1,18,5,2,1},{1025,18,2,2,0},{1,18,65,2,0},{1,18,64,2,1},{1,18,2,33,0}}){
    bool rejected=false;try{dw_stream::Recipe recipe{values[0],values[1],values[2],values[3],bool(values[4])};}
    catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  int calls=0;
  auto tiling=[&](int64_t width){++calls;return conv3x3w_strips(width);};
  for(bool stride2:{false,true})for(int64_t width:{16,64,128})for(int64_t input:{64,128,512}){
    const int64_t spatial=stride2?32:16;
    const auto geometry=dw_stream::geometry({2,input,spatial,stride2?2*width:width},{2,256,16,width},
                                           {256,input,3,3},stride2,tiling);assert(geometry);
    assert(geometry->batch==2 && geometry->cin==(stride2?4*input:input) && geometry->real_cin==input);
    assert(geometry->h==16 && geometry->w==width && geometry->cout==256 && geometry->x_rs==0 && geometry->d_rs==0 && geometry->passes.empty());
    // A stride-1 grid wider than a packed window is one wide strip.
    auto expected=conv3x3w_strips(width);
    if(!stride2 && width+2>dw_stream::kMaxPackedWp) expected={1,width,width};
    assert(geometry->strips==expected.s && geometry->strip_out==expected.so && geometry->grid_w==expected.wg && geometry->wp==expected.wg+2);
    const int64_t count=2*expected.s*18*(expected.wg+2);
    assert(geometry->groups==(count+2047)/2048 && geometry->chunks==(stride2?4*input:input)/64 && geometry->cochunks==4);
    auto required=dw_stream::require_program(dw_stream::recipe(*geometry),c);
    assert(!required.needs.capabilities.empty() && geometry->passes.empty());
  }
  const int before=calls;
  for(const auto& input:std::vector<dw_stream::Shape>{{0,64,16,16},{2,64,17,16},{2,63,16,16},{2,1024,16,16}})
    assert(!dw_stream::geometry(input,{2,128,8,8},{128,input[1],3,3},true,tiling));
  assert(calls==before);
  assert(!dw_stream::geometry({INT64_MAX,64,16,16},{INT64_MAX,128,16,16},{128,64,3,3},false,tiling));
  assert(!dw_stream::geometry({2,64,16,16},{2,128,16,16},{128,64,1,1},false,tiling));
  const int bounded=calls;
  assert(!dw_stream::geometry({2,64,16,INT64_MAX},{2,128,16,INT64_MAX},{128,64,3,3},false,tiling));
  assert(calls==bounded);
  const auto partial=dw_stream::geometry({2,3,16,16},{2,7,16,16},{7,3,3,3},false,tiling);
  assert(partial && partial->chunks==1 && partial->cochunks==1);
  const dw_operand_geometry::Request native_request{{2,128,16,16},{2,256,16,16},{256,128,3,3},1,1,false};
  auto native=dw_execution::declare_native(native_request,tiling,c);assert(native);
  std::optional<dw_execution::Recipe> retained{*native};
  assert(dw_execution::native_geometry(retained,native_request) && !dw_execution::transformed_operands(retained,native_request));
  const auto& owned=std::get<dw_execution::Native>(*retained);
  assert(&dw_execution::field_inputs(*retained)->geometry==&owned);
  assert((std::get<dw_execution::SampledInput>(dw_execution::field_inputs(*retained)->input_map).steps==std::array<int64_t,4>{1,1,1,1}));
  assert(dw_execution::flat_output(*retained,native_request.weight));
  auto different_weight=native_request.weight;different_weight[1]/=2;
  assert(!dw_execution::flat_output(*retained,different_weight));
  assert(owned.work.recipe.passes.empty() && owned.work.needs.capabilities==std::set<std::string>{c.engine_of.at("conv3x3w_dw")});
  const dw_operand_geometry::Request phase_request{{8,64,8,8},{8,128,4,4},{128,64,3,3},2,1,false};
  auto phase_declared=dw_execution::declare_native(phase_request,tiling,c);assert(phase_declared);
  auto phase_output=dw_execution::flat_output(dw_execution::Recipe{*phase_declared},phase_request.weight);
  assert(phase_output && phase_output->values()==128*64*9 && std::holds_alternative<dw_stream::PhaseFlat>(phase_output->projection));
  auto phase_plan=phase_declared->work.recipe;Runtime::describe_passes(phase_plan);phase_output->validate(phase_plan);
  const auto phase_stream=phase_output->pass(phase_plan.passes[0]);assert(phase_stream.key=="g1_w6_c4_d2_p0_q0_s_F64x128");
  auto changed=native_request;changed.input[0]=3;assert(!dw_execution::native_geometry(retained,changed));
  changed=native_request;changed.stride=2;assert(!dw_execution::native_geometry(retained,changed));
  native->request.input[0]=99;assert(dw_execution::native_geometry(retained,native_request));
  auto transformed=dw_operand_geometry::plan({2,128,16,16},{2,256,16,16},{256,128,1,1},1,0,false);assert(transformed);
  retained=dw_execution::declare_transformed(*transformed,tiling,c);
  assert(dw_execution::flat_output(*retained,transformed->request.weight)->kernel()==1);
  const auto original_inputs=dw_execution::field_inputs(*retained);
  assert(original_inputs && original_inputs->geometry.request.input==transformed->request.input &&
         original_inputs->geometry.request.gradient==transformed->request.gradient && original_inputs->geometry.request.weight[2]==3);
  auto wrong_inputs=*retained;std::get<dw_execution::Native>(std::get<dw_execution::Transformed>(wrong_inputs).primary).request.input[1]++;
  assert(!dw_execution::field_inputs(wrong_inputs));
  for(int64_t extent:{15,16}) {
    auto phase00=dw_operand_geometry::plan({2,128,extent,extent},{2,256,8,8},{256,128,1,1},2,0,false);assert(phase00);
    dw_execution::Recipe sampled=dw_execution::declare_transformed(*phase00,tiling,c);
    const auto inputs=dw_execution::field_inputs(sampled);assert(inputs);
    assert((std::get<dw_execution::SampledInput>(inputs->input_map).steps==std::array<int64_t,4>{1,1,2,2}));
    assert(inputs->geometry.request.input==phase00->primary.input && inputs->geometry.request.gradient==phase00->request.gradient);
    auto bad=sampled;std::get<dw_execution::Native>(std::get<dw_execution::Transformed>(bad).primary).request.input[2]++;
    assert(!dw_execution::field_inputs(bad));
    bad=sampled;std::get<dw_execution::Native>(std::get<dw_execution::Transformed>(bad).primary).request.gradient[2]++;
    assert(!dw_execution::field_inputs(bad));
  }
  {
    const dw_operand_geometry::Request request{{8,576,1,1},{8,17,1,1},{17,27,1,1},1,0,false};
    const pixel_columns::Layout columns(3,9);
    auto pixel=dw_execution::declare_pixel(request,columns,tiling,c);assert(pixel);
    std::optional<dw_execution::Recipe> recipe{*pixel};
    const auto* work=dw_execution::pixel_geometry(recipe,request,columns);
    assert(work && work->cin==576 && work->cout==17 && work->passes.empty());
    assert(!dw_execution::native_geometry(recipe,request) && !dw_execution::transformed_operands(recipe,request));
    assert(!dw_execution::pixel_geometry(recipe,request,pixel_columns::Layout(9,3)));
    const auto output=dw_execution::flat_output(*recipe,request.weight);
    assert(output && output->cin==27 && output->cout==17 && output->kernel()==1 && output->matches(*work));
    auto wrong=request;wrong.weight[1]++;
    assert(!dw_execution::pixel_geometry(recipe,wrong,columns) && !dw_execution::flat_output(*recipe,wrong.weight));
  }
  {
    const dw_operand_geometry::Request request{{8,4096,1,1},{8,17,1,1},{17,4096,1,1},1,0,false};
    const pixel_columns::Layout columns(64,64);
    auto pixel=dw_execution::declare_pixel(request,columns,tiling,c);assert(pixel);
    const auto& plan=pixel->work.recipe;
    assert(plan.chunks==64 && plan.passes.empty());
    assert(!dw_stream::geometry(request.input,request.gradient,{17,4096,3,3},false,tiling));
    const auto recipe=dw_stream::recipe(plan);
    for(const auto& source:std::vector<dw_stream::Input>{dw_stream::PackedRows{},dw_stream::DirectRows{128}}) {
      bool rejected=false;
      try {dw_stream::describe(recipe,{source,dw_stream::PackedRows{}});} catch(const std::invalid_argument&) {rejected=true;}
      assert(rejected);
    }
    const auto passes=dw_stream::describe(recipe,{dw_stream::DirectRows{4096},dw_stream::PackedRows{}});
    assert(passes.size()==32 && passes.back().first.find("_p31_q0_xr4096")!=std::string::npos);
    assert(dw_stream::describe(recipe,{dw_stream::DirectRows{128,1<<20},dw_stream::PackedRows{}}).size()==32);
    const dw_execution::Recipe retained=*pixel;
    assert(dw_execution::flat_output(retained,request.weight)->matches(plan));
  }
  assert(dw_execution::transformed_operands(retained,transformed->request));
  assert(!dw_execution::native_geometry(retained,native_request));
  const dw_operand_geometry::Request recursive{transformed->primary.input,transformed->primary.gradient,transformed->primary.weight,1,1,false};
  assert(!dw_execution::transformed_operands(retained,recursive));
  assert(dw_execution::transformed_geometry(retained,recursive));
  auto wrong=recursive;wrong.gradient[1]+=1;assert(!dw_execution::transformed_geometry(retained,wrong));
  auto four_choices=dw_operand_geometry::plan({8,32,8,8},{8,64,4,4},{64,32,4,4},2,1,false);assert(four_choices);
  dw_execution::Recipe four_declared=dw_execution::declare_transformed(*four_choices,tiling,c);
  const auto four_inputs=dw_execution::field_inputs(four_declared);assert(four_inputs);
  assert(std::get<dw_execution::PhaseInput>(four_inputs->input_map).channels==32 &&
         four_inputs->order==dw_execution::FieldInputOrder::Original && four_inputs->padded);
  assert(four_inputs->padded->work.recipe.cin==256);
  auto malformed=four_declared;
  std::get<dw_execution::Native>(std::get<dw_execution::Transformed>(malformed).primary).request.input[1]++;
  assert(!dw_execution::field_inputs(malformed));
  auto transpose=dw_operand_geometry::plan({8,32,4,4},{8,64,8,8},{32,64,4,4},2,1,true);assert(transpose);
  dw_execution::Recipe transpose_declared=dw_execution::declare_transformed(*transpose,tiling,c);
  const auto transpose_inputs=dw_execution::field_inputs(transpose_declared);assert(transpose_inputs);
  assert(transpose_inputs->order==dw_execution::FieldInputOrder::Transposed &&
         std::get<dw_execution::PhaseInput>(transpose_inputs->input_map).channels==64 &&
         transpose_inputs->geometry.request.gradient==transpose->request.input);
  malformed=transpose_declared;
  std::get<dw_execution::Native>(std::get<dw_execution::Transformed>(malformed).primary).request.gradient[1]++;
  assert(!dw_execution::field_inputs(malformed));
  auto four_output=dw_execution::flat_output(four_declared,four_choices->request.weight);
  assert(four_output && four_output->kernel()==4 && four_output->phase_stride()==32 && four_output->values()==64*32*16);
  assert(four_output->pass({"g1","--groups 1"}).key=="g1_F32x64_K4R32");
  auto columns_choices=dw_operand_geometry::plan({8,3,8,8},{8,4,8,8},{4,3,5,5},1,2,false);assert(columns_choices);
  dw_execution::Recipe columns_declared=dw_execution::declare_transformed(*columns_choices,tiling,c);
  const auto column_inputs=dw_execution::field_inputs(columns_declared);assert(column_inputs);
  const auto column_map=std::get<dw_execution::ColumnInput>(column_inputs->input_map);
  assert(column_map.kernel==5 && column_map.stride==1 && column_map.padding==2 &&
         column_inputs->geometry.work.recipe.cin==75 && column_inputs->stem);
  malformed=columns_declared;
  std::get<dw_execution::Native>(std::get<dw_execution::Transformed>(malformed).primary).request.input[1]++;
  assert(!dw_execution::field_inputs(malformed));
  auto columns_output=dw_execution::flat_output(columns_declared,columns_choices->request.weight);
  assert(columns_output && columns_output->kernel()==5 && columns_output->values()==4*3*25);
  assert(columns_output->pass({"g1","--groups 1"}).key=="g1_F75x4_K1");
  auto stem=dw_operand_geometry::plan({2,3,16,16},{2,128,8,8},{128,3,7,7},2,3,false);assert(stem && stem->stem);
  retained=dw_execution::declare_transformed(*stem,tiling,c);
  const dw_operand_geometry::Request columns{stem->primary.input,stem->primary.gradient,stem->primary.weight,1,1,false};
  const dw_operand_geometry::Request rows{stem->stem->input,stem->stem->gradient,stem->stem->weight,1,1,false};
  const auto* primary=dw_execution::transformed_geometry(retained,columns);
  const auto* alternate=dw_execution::transformed_geometry(retained,rows);
  assert(primary && alternate && primary->cin==147 && alternate->cin==64 && primary!=alternate);
  const auto stem_fields=dw_execution::field_inputs(*retained);
  assert(stem_fields && stem_fields->stem && &stem_fields->stem->work.recipe==alternate);
  // Equal scalar geometry does not make column padding into stem border data.
  auto equal_choices=dw_operand_geometry::plan({2,1,8,8},{2,4,9,9},{4,1,8,8},1,4,false);assert(equal_choices && equal_choices->stem);
  dw_execution::Recipe equal_declared=dw_execution::declare_transformed(*equal_choices,tiling,c);
  const auto equal_fields=dw_execution::field_inputs(equal_declared);
  assert(equal_fields && equal_fields->stem && equal_fields->geometry.work.recipe.cin==64 && equal_fields->stem->work.recipe.cin==64);
  assert(std::get<dw_execution::ColumnInput>(equal_fields->input_map).kernel==8);
  dw_stream::FlatGradient stem_output(3,128,dw_stream::StemFlat{7,2,3});stem_output.validate(*alternate);
  assert(stem_output.pass({"g1","--groups 1"}).key=="g1_F3x128_K7S2P3");
  assert(!stem_output.same(dw_stream::FlatGradient(3,128,dw_stream::StemFlat{7,2,2})));
  assert(dw_execution::transformed_operands(retained,stem->request));
  assert(!dw_execution::transformed_operands(retained,columns) && !dw_execution::transformed_operands(retained,rows));
  auto oversized=dw_operand_geometry::plan({2,4096,16,16},{2,128,16,16},{128,4096,1,1},1,0,false);assert(oversized);
  retained=dw_execution::declare_transformed(*oversized,tiling,c);
  assert(std::holds_alternative<dw_execution::UnsupportedGeometry>(std::get<dw_execution::Transformed>(*retained).primary));
  assert(!dw_execution::field_inputs(*retained));
  assert(dw_execution::transformed_operands(retained,oversized->request));
  const dw_operand_geometry::Request unsupported{oversized->primary.input,oversized->primary.gradient,oversized->primary.weight,1,1,false};
  assert(!dw_execution::transformed_geometry(retained,unsupported));
  retained.reset();assert(!dw_execution::native_geometry(retained,native_request) && !dw_execution::transformed_operands(retained,native_request));
  Conv3x3wDwPlan p;
  while(std::cin>>p.groups>>p.wp>>p.chunks>>p.cochunks>>p.stride2>>p.x_rs>>p.d_rs){
    // Requirements need neither input layout, tensor, runtime, job nor state.
    auto declared=dw_stream::require_program({p.groups,p.wp,p.chunks,p.cochunks,p.stride2},c);
    assert(declared.needs.capabilities==std::set<std::string>{c.engine_of.at("conv3x3w_dw")});
    assert(declared.needs.profile==c.target+"/"+c.profile);
    Runtime::describe_passes(p);
    std::cout<<p.passes.size()<<'\n';
    for(const auto& pass:p.passes){
      const auto state=dw_stream::state_pass(pass);
      std::cout<<pass.first<<'\t'<<pass.second<<'\t'<<state.key<<'\t'<<state.args<<'\n';
    }
  }
}
'''.replace("ADAPTER", adapter).replace("SETUP", catalogue_setup(catalogue())).replace("LIMITS", limits).replace("STRIPS", strips)
        cases = [(groups, wp, chunks, outputs, stride2, x, d)
                 for groups, wp, chunks, outputs, stride2 in
                 [(1, 18, 1, 1, 0), (3, 66, 5, 3, 0), (1024, 18, 32, 32, 0),
                  (1, 18, 4, 2, 1), (3, 66, 8, 5, 1), (1, 18, 32, 32, 1)]
                 for x, d in [(0, 0), (64, 0), (0, 128), (256, 128)]]
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "dw.cpp", Path(folder) / "dw"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            result = subprocess.run([str(binary)], input="".join(" ".join(map(str, case)) + "\n" for case in cases),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        lines = iter(result.stdout.splitlines())
        for groups, wp, chunks, outputs, stride2, x, d in cases:
            ci_count = chunks // 4 if stride2 else (chunks + 1) // 2
            co_count = (outputs + 1) // 2
            self.assertEqual(int(next(lines)), ci_count * co_count)
            for ci in range(ci_count):
                for co in range(co_count):
                    key, args, state_key, state_args = next(lines).split("\t")
                    expected = dict(groups=groups, wp=wp, chunks=chunks, cochunks=outputs, ci_pass=ci, co_pass=co)
                    expected.update({name: value for name, value in (("x_rs", x), ("d_rs", d), ("s2", stride2)) if value})
                    tokens = shlex.split(args)
                    actual = {name.removeprefix("--").replace("-", "_"): int(value)
                              for name, value in zip(tokens[::2], tokens[1::2], strict=True)}
                    self.assertEqual(actual, expected)
                    self.assertEqual(key, namespace["stream_key"](**actual))
                    self.assertEqual(state_key, namespace["stream_key"](**actual, g_state=1))
                    self.assertEqual(state_args, args + " --g-state 1")
        self.assertEqual(list(lines), [])


if __name__ == "__main__":
    unittest.main()
