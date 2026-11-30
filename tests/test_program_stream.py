"""Resolve emitted stream selectors from the compiler catalogue in native code."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from program_catalogue import catalogue
from cpp_program_catalogue import catalogue_setup


class ProgramStreamTest(unittest.TestCase):
    def test_native_stream_requirements_follow_catalogue_modes(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        data = catalogue()
        setup = catalogue_setup(data)
        native = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
        stripe_source = (native / 'max_pool_stripe_execution.inc').read_text()
        stripe_lower = stripe_source.split('  void lower() {', 1)[1].split('\n  }', 1)[0]
        source = r'''
#include "program_stream.h"
#include <cassert>
using namespace program_stream;
int main() {
  Catalogue c;
SETUP
  c.validate();
  auto& catalogue = program_stream::catalogue();
  catalogue = c;
  {
    std::vector<Stream> stream;
    for (const auto& geometry : {std::string("1x64x4x130x2x65"), std::string("1x64x4x130x2x65x2x2x2x2x0x0x1x1x1")}) {
      STRIPE_LOWER
      assert(c.compiler_key(stream.back()) == "max_pool_stripe_" + geometry);
      assert(stream.back().arguments == "--stripe " + geometry);
    }
  }
  assert(c.compiler_key({"conv3x3w_dw", "dw:gradient", "--groups 1", {}}) == "dw_gradient");
  assert(c.compiler_key({"adam", "adam:state", "--chunks 1", {}}) == "adam_state");
  Stream stream{"conv3x3w", "key", "args", WindowSelectors{}};
  auto set = [&](const std::string& field, int64_t value) {
    auto it = std::find(kWindowFields.begin(), kWindowFields.end(), field);
    assert(it != kWindowFields.end());
    (*stream.selectors)[size_t(it - kWindowFields.begin())] = value;
  };
  assert(c.select(stream).window_engine == "conv");
  // Every selector can change independently. DMA pre-runs have no matmul,
  // even when the graph stage that emitted them is a convolution.
  for (const auto& mode : c.modes) {
    for (const auto& field : mode.any) {
      *stream.selectors = {};
      set(field, 16);
      const auto selected = c.select(stream);
      const auto declared = c.select(stream.family, stream.selectors);
      const auto features = window_features(*stream.selectors);
      const auto unbound = c.select_features(stream.family, features);
      assert(unbound.needs.profile == selected.needs.profile && unbound.needs.capabilities == selected.needs.capabilities);
      assert(declared.needs.profile == selected.needs.profile && declared.needs.capabilities == selected.needs.capabilities);
      assert(selected.window_engine == mode.engine && selected.fragments.empty());
      assert(selected.needs.capabilities == std::set<std::string>{"window/engine/" + mode.engine});
    }
  }
  *stream.selectors = {};
  set("prologue", 2); set("stats", 1); set("epilogue", 128);
  auto selected = c.select(stream);
  assert((selected.fragments == std::vector<std::string>{"prologue", "stats", "epilogue"}));
  assert(selected.needs.capabilities.size() == 4);
  assert(selected.needs.profile == c.target + "/" + c.profile);
  for(int64_t width : {64,128,256,512}) {
    set("epilogue",width);
    const auto unbound=c.select_features(stream.family,window_features(*stream.selectors));
    assert(unbound.needs.capabilities==selected.needs.capabilities);
  }
  bool invalid = false;
  set("split", 16);
  try { c.select(stream); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);  // An attached arithmetic fragment cannot follow a DMA-only mode.
  *stream.selectors = {};
  set("mat", 1); set("maxp", 1);
  assert(c.select(stream).window_engine == "materialize");
  auto materialize = std::find_if(c.modes.begin(), c.modes.end(), [](const Mode& m) { return m.engine == "materialize"; });
  auto maximum = std::find_if(c.modes.begin(), c.modes.end(), [](const Mode& m) { return m.engine == "max"; });
  std::iter_swap(materialize, maximum);
  c.validate();
  assert(c.select(stream).window_engine == "max");  // Precedence is data, not a native mode ladder.
  for (auto family : {"conv3x3w_dw", "adam"}) {
    Stream fixed{family, "key", "args", {}};
    assert(c.select(fixed).needs.capabilities == std::set<std::string>{c.engine_of.at(family)});
    fixed.selectors = WindowSelectors{};
    invalid = false;
    try { c.select(fixed); } catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);
  }
  assert(c.select("adam", std::nullopt).needs.capabilities == std::set<std::string>{"state"});
  assert(c.select_features("adam",std::nullopt).needs.capabilities==std::set<std::string>{"state"});
  for(const auto& bad : std::vector<std::pair<std::string,std::optional<WindowFeatures>>>{
      {"missing",std::nullopt},{"conv3x3w",std::nullopt},{"adam",WindowFeatures{}}}) {
    invalid=false;try{c.select_features(bad.first,bad.second);}catch(const std::invalid_argument&){invalid=true;}assert(invalid);
  }
  for (const auto& bad : std::vector<std::pair<std::string,std::optional<WindowSelectors>>>{
      {"missing",std::nullopt},{"conv3x3w",std::nullopt},{"adam",WindowSelectors{}}}) {
    invalid=false;try{c.select(bad.first,bad.second);}catch(const std::invalid_argument&){invalid=true;}assert(invalid);
  }
  invalid=false;try{selector_index("missing");}catch(const std::invalid_argument&){invalid=true;}assert(invalid);
  for (Stream bad : {Stream{"missing", "key", "args", {}}, Stream{"conv3x3w", "key", "args", {}}}) {
    invalid = false;
    try { c.select(bad); } catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);
  }
  set("mat", -1);
  invalid = false;
  try { c.select(stream); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
  // Dense emits an actual transport/ingress/pack/contraction sequence.
  const auto window = [&](const char* mode, const char* key) {
    WindowSelectors opts{}; opts[selector_index(mode)]=1;
    return Stream{"conv3x3w", c.submission_key("conv3x3w",key), {}, opts};
  };
  const auto adam = [&](const char* key) {
    return Stream{"adam", c.submission_key("adam",key), {}, {}};
  };
  const auto transport=window("sample_stream","sample_stream_0_2_64_1_1_128_0_0_0_0_128_0");
  const auto contraction=window("dense","dense_b2_k2_n1_j0");
  const auto ingress=adam("dense_ingress_k64_o64_c0_p0_m0");
  const auto pack=adam("dense_pack_k128_o128_t0_j0");
  assert(c.select(ingress).needs.capabilities==c.select(pack).needs.capabilities);
  const std::vector<ScheduledKernel> declared{
      {c.select(transport).needs,true}, {c.select(window("fold_worker","fold_worker_1")).needs,true},
      {c.select(ingress).needs,true,c.submission_key("adam","dense_ingress_")},
      {c.select(pack).needs,false,c.submission_key("adam","dense_pack_")},
      {c.select(contraction).needs}, {c.select(transport).needs,true}};
  assert(align_schedule(declared,{transport,ingress,pack,contraction,transport},c)==
         std::vector<size_t>({0,2,3,4,5}));  // cold P
  assert(align_schedule(declared,{transport,pack,contraction,transport},c)==
         std::vector<size_t>({0,3,4,5}));  // resident P keeps the mandatory slot/image
  auto impostor=transport; impostor.key=pack.key;  // correct name, wrong capabilities
  for (const StreamList& wrong : {StreamList{ingress,contraction}, StreamList{pack,ingress,contraction},
                                 StreamList{pack,pack,contraction}, StreamList{impostor,contraction}}) {
    invalid=false;
    try {align_schedule(declared,wrong,c);} catch(const std::invalid_argument&) {invalid=true;}
    assert(invalid);
  }
  const Stream indexed{"float_ce_nll",c.submission_key("float_ce_nll","nll_indexed2500x12289x5x-100"),"--nll-indexed 2500x12289x5x-100"};
  const auto fitted=c.select_handler("float_ce_nll","fitted").needs;
  const auto indexed_needs=c.select(indexed).needs;
  assert(indexed_needs.capabilities.count("float_ce_nll/fragment/indexed"));
  invalid=false;
  try { align_schedule({ScheduledKernel(fitted)},{indexed},c); } catch(const std::invalid_argument&) { invalid=true; }
  assert(invalid);
  assert(align_schedule({ScheduledKernel(indexed_needs)},{indexed},c)==std::vector<size_t>{0});
  auto combined=indexed_needs;combined.capabilities.insert(fitted.capabilities.begin(),fitted.capabilities.end());
  assert(c.request_json(combined).find("\"fragments\":[\"fitted\",\"indexed\"]")!=std::string::npos);
  c.fields.insert("foreign");
  invalid = false;
  try { c.validate(); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
}
'''.replace("SETUP", setup).replace('STRIPE_LOWER', stripe_lower)
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "streams.cpp", Path(folder) / "streams"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
