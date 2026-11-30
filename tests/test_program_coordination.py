"""Native cold proposals use real stream requirements, not graph-region labels."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from program_catalogue import DwRequest, OptimizerRequest, ProgramRequest, WindowRequest, catalogue
from engine_catalogue import ProgramSelection
from cpp_program_catalogue import catalogue_setup, cpp_string


class ProgramCoordinationTest(unittest.TestCase):
    def test_native_proposals_build_the_whole_union_and_reuse_verified_candidates(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        window = WindowRequest(ProgramSelection(("conv",), ()))
        encode = lambda engines: json.dumps(ProgramRequest(tuple(engines)).to_dict(), sort_keys=True, separators=(",", ":"))
        source = r'''
#include "program_coordination.h"
#include "program_coordination_legacy.h"
#include "step_schedule.h"
#include <cassert>
#include <chrono>
#include <random>
#include <sys/resource.h>
using namespace program_coordination;
int main() {
  program_stream::Catalogue c;
SETUP
  c.validate();
  program_stream::StreamList streams{{"conv3x3w", "window", "--groups 1", program_stream::WindowSelectors{}},
                                      {"conv3x3w_dw", "gradient", "--groups 1", {}},
                                      {"adam", "optimizer", "--chunks 160", {}}};
  auto proposals = propose(streams, c);
  assert(proposals.stages.size() == 3 && proposals.requests.size() == 7);
  std::vector<pp::Requirement> requirements;
  for(const auto& stream:streams)requirements.push_back(c.select(stream).needs);
  const auto declared=propose_requirements(requirements,c);
  assert(declared.stages.size()==proposals.stages.size() && declared.requests.size()==proposals.requests.size());
  for(const auto& [key,request]:proposals.requests){
    const auto& from_metadata=declared.requests.at(key);
    assert(request.needs.profile==from_metadata.needs.profile && request.needs.capabilities==from_metadata.needs.capabilities && request.seed==from_metadata.seed);
  }
  // Compare the exact request/seed map with exhaustive cyclic runs, including
  // wrapped blocks, forbidden cuts, and schedules with no cut at all.
  for (unsigned sequence = 0; sequence < 243; ++sequence) {
    std::vector<pp::Requirement> input;
    for (unsigned v = sequence, i = 0; i < 5; ++i, v /= 3) input.push_back(requirements[v % 3]);
    for (unsigned mask = 0; mask < 32; ++mask) {
      std::vector<bool> cuts;
      std::vector<size_t> starts;
      std::map<std::string, size_t> expected;
      auto whole = input[0];
      for (size_t i = 0; i < input.size(); ++i) {
        cuts.push_back(mask & (1u << i));
        if (cuts.back()) starts.push_back(i);
        expected.emplace(c.request_json(input[i]), i);
        whole.capabilities.insert(input[i].capabilities.begin(), input[i].capabilities.end());
      }
      expected.emplace(c.request_json(whole), 0);
      for (size_t start : starts) {
        pp::Requirement run{whole.profile, {}};
        for (size_t len = 0; len < input.size(); ++len) {
          size_t i = (start + len) % input.size();
          run.capabilities.insert(input[i].capabilities.begin(), input[i].capabilities.end());
          if (cuts[(i + 1) % input.size()]) expected.emplace(c.request_json(run), start);
        }
      }
      auto actual = propose_requirements(input, c, cuts);
      assert(actual.requests.size() == expected.size());
      for (const auto& [key, seed] : expected) assert(actual.requests.at(key).seed == seed);
    }
  }
  std::vector<pp::Requirement> long_schedule;
  for (size_t i = 0; i < 32768; ++i) long_schedule.push_back(requirements[i % 2]);
  long_schedule.push_back(requirements[2]);
  const auto long_proposals = propose_requirements(long_schedule, c);
  assert(long_proposals.stages.size() == long_schedule.size() && long_proposals.requests.size() == 7);
  // Compare full coordination with the whole-step run reduction, including
  // cold, partially built, and rejected catalogues and cyclic wrap cases.
  std::mt19937 random(421);
  for(int trial=0;trial<1000;++trial) {
    step_schedule::Kernels kernels;
    for(int r=0, count=1+random()%9;r<count;++r) {
      const auto& req=requirements[random()%requirements.size()];
      for(int i=0, length=1+random()%8;i<length;++i) kernels.push_back({req});
    }
    step_schedule::KernelReferences refs; std::vector<pp::Requirement> full;
    for(const auto& kernel:kernels) {refs.push_back(&kernel);full.push_back(kernel.needs);}
    auto runs=step_schedule::selection_runs(refs);
    auto a=propose_requirements(full,c), b=propose_requirements(runs.requirements,c);
    assert(a.requests.size()==b.requests.size());
    Facts facts;
    for(const auto& [key, request]:a.requests) {
      assert(b.requests.count(key));
      switch(random()%3) {case 0:facts.emplace(key,pp::Verified{});break;
        case 1:facts.emplace(key,pp::Rejected{pp::Resource::Code,2,1});break;}
    }
    auto x=choose(a,facts), y=choose(b,facts); assert(x.result.index()==y.result.index());
    auto ids=[](const auto& choice,const auto& indexes) {std::set<std::string> result;
      for(auto i:indexes) result.insert(choice.candidates.at(i).identity);return result;};
    if(auto* ready=std::get_if<pp::Ready>(&x.result)) {
      auto& reduced=std::get<pp::Ready>(y.result); std::vector<std::string> expanded;
      for(size_t i=0;i<reduced.programs.size();++i)
        expanded.insert(expanded.end(),runs.lengths[i],y.candidates.at(reduced.programs[i]).identity);
      assert(expanded.size()==ready->programs.size());
      for(size_t i=0;i<expanded.size();++i) assert(expanded[i]==x.candidates.at(ready->programs[i]).identity);
    } else if(auto* pending=std::get_if<pp::NeedsBuild>(&x.result))
      assert(ids(x,pending->programs)==ids(y,std::get<pp::NeedsBuild>(y.result).programs));
    else if(auto* missing=std::get_if<pp::NeedsComposition>(&x.result)) {
      auto pairs=[](const auto& choice,const auto& indexes) {std::set<std::pair<std::string,std::string>> result;
        for(auto [l,r]:indexes) result.insert(std::minmax(choice.candidates[l].identity,choice.candidates[r].identity));return result;};
      assert(pairs(x,missing->programs)==pairs(y,std::get<pp::NeedsComposition>(y.result).programs));
    }
  }
  // Independent snapshot of the pre-reduction proposer, coordinator choice,
  // and DP, including their original per-stage data and tie breaking.
  for(int trial=0;trial<5000;++trial) {
    std::vector<pp::Requirement> input; std::vector<bool> cuts;
    for(int r=0, count=1+random()%12;r<count;++r) {
      auto req=requirements[random()%requirements.size()];
      for(int i=0, length=1+random()%8;i<length;++i) {
        input.push_back(req); cuts.push_back(random()%3!=0);
      }
    }
    auto old=legacy_program_coordination::propose_requirements(input,c,cuts);
    auto now=propose_requirements(input,c,cuts);
    assert(old.requests.size()==now.requests.size());
    Facts facts;
    for(const auto& [key,request]:old.requests) {
      assert(now.requests.at(key).seed==request.seed);
      switch(random()%3) {case 0:facts.emplace(key,pp::Verified{});break;
        case 1:facts.emplace(key,pp::Rejected{pp::Resource::Code,2,1});break;}
    }
    auto x=legacy_program_coordination::choose(old,facts); auto y=choose(now,facts);
    if(x.result.index()!=y.result.index()) {
      std::fprintf(stderr,"mismatch trial %d old %zu new %zu\n",trial,x.result.index(),y.result.index());
      for(size_t i=0;i<input.size();++i) std::fprintf(stderr,"%zu:%s:%d ",i,c.request_json(input[i]).c_str(),int(cuts[i]));
      std::fprintf(stderr,"\n");
      for(const auto& [key,value]:facts) std::fprintf(stderr,"fact %s %zu\n",key.c_str(),value.index());
      std::abort();
    }
    auto ids=[](const auto& choice,const auto& indexes) {std::set<std::string> result;
      for(auto i:indexes) result.insert(choice.candidates.at(i).identity);return result;};
    if(auto* a=std::get_if<pp::Ready>(&x.result)) {
      auto& b=std::get<pp::Ready>(y.result); assert(a->programs.size()==b.programs.size());
      for(size_t i=0;i<a->programs.size();++i)
        assert(x.candidates[a->programs[i]].identity==y.candidates[b.programs[i]].identity);
      assert(a->switches==b.switches && a->conflicts.size()==b.conflicts.size());
      for(size_t i=0;i<a->conflicts.size();++i) {
        assert(a->conflicts[i].resource==b.conflicts[i].resource);
        assert(a->conflicts[i].required==b.conflicts[i].required && a->conflicts[i].capacity==b.conflicts[i].capacity);
      }
    } else if(auto* a=std::get_if<pp::NeedsBuild>(&x.result))
      assert(ids(x,a->programs)==ids(y,std::get<pp::NeedsBuild>(y.result).programs));
    else if(auto* a=std::get_if<pp::NeedsComposition>(&x.result)) {
      auto pairs=[](const auto& choice,const auto& indexes) {std::set<std::pair<std::string,std::string>> result;
        for(auto [l,r]:indexes) result.insert(std::minmax(choice.candidates[l].identity,choice.candidates[r].identity));return result;};
      assert(pairs(x,a->programs)==pairs(y,std::get<pp::NeedsComposition>(y.result).programs));
    }
  }
  {
    auto basis=requirements;
    for(const auto& [family,engine]:c.engine_of) {
      if(engine=="window") continue;
      auto req=c.select(family,std::nullopt).needs;
      if(std::none_of(basis.begin(),basis.end(),[&](const auto& x){return x.capabilities==req.capabilities;})) {
        basis.push_back(req); break;
      }
    }
    assert(basis.size()>=4);
    std::vector<pp::Requirement> distinct;
    for(unsigned mask=1;mask<16 && distinct.size()<10;++mask) {
      auto req=basis[0]; req.capabilities.clear();
      for(unsigned i=0;i<4;++i) if(mask&(1u<<i))
        req.capabilities.insert(basis[i].capabilities.begin(),basis[i].capabilities.end());
      c.request_json(req); distinct.push_back(std::move(req));
    }
    std::vector<pp::Requirement> large; large.reserve(350000);
    std::vector<bool> cuts; cuts.reserve(350000);
    for(size_t i=0;i<350000;++i) {large.push_back(distinct[i/35000]); cuts.push_back(i%7==0);}
    auto start=std::chrono::steady_clock::now();
    auto proposals=propose_requirements(large,c,cuts);
    auto choice=choose(proposals,{});
    assert(std::holds_alternative<pp::NeedsBuild>(choice.result));
    assert(std::chrono::steady_clock::now()-start<std::chrono::seconds(5));
    struct rusage usage{}; assert(!getrusage(RUSAGE_SELF,&usage)); assert(usage.ru_maxrss<200*1024);
    std::fprintf(stderr,"arbitrary-cut coordination scale: peak RSS %ld KiB; selection %.3f s\n",usage.ru_maxrss,
      std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    // Alternation defeats run reduction; requirement and prefix identities
    // must nevertheless remain compact per position.
    for(size_t i=0;i<large.size();++i) {large[i]=distinct[i%distinct.size()]; cuts[i]=true;}
    start=std::chrono::steady_clock::now();
    auto alternating=choose(propose_requirements(large,c,cuts),{});
    assert(std::holds_alternative<pp::NeedsBuild>(alternating.result));
    assert(std::chrono::steady_clock::now()-start<std::chrono::seconds(10));
    assert(!getrusage(RUSAGE_SELF,&usage)); assert(usage.ru_maxrss<200*1024);
    std::fprintf(stderr,"alternating coordination scale: peak RSS %ld KiB; selection %.3f s\n",usage.ru_maxrss,
      std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
  }
  bool bad_requirement=false;
  try{propose_requirements({{"foreign",{"dw"}}},c);}catch(const std::invalid_argument&){bad_requirement=true;}assert(bad_requirement);

  const std::string all = ALL, window = WINDOW, update = UPDATE;
  auto cold = choose(proposals, {});
  const auto& pending = std::get<pp::NeedsBuild>(cold.result);
  assert(pending.programs.size() == 1 && cold.candidates[pending.programs[0]].identity == all);
  for (const auto& [canonical, request] : proposals.requests) {
    assert(request.seed < streams.size());
    const pp::Candidate candidate{canonical, request.needs, pp::Unbuilt{}};
    assert(pp::covers(candidate, proposals.stages[request.seed]));
  }
  // A rejected union rejects its unbuilt supersets: the whole union is not
  // compiled after the window + dW union overflowed.
  Facts overflow{{PAIR, pp::Rejected{pp::Resource::CoreData, 65664, 65536}}};
  auto pruned = choose(proposals, overflow);
  for (const auto& candidate : pruned.candidates)
    if (candidate.identity == all) {
      const auto& inferred = std::get<pp::Rejected>(candidate.outcome);
      assert(inferred.resource == pp::Resource::CoreData && inferred.required == 65664);
    }
  for (auto i : std::get<pp::NeedsBuild>(pruned.result).programs) assert(pruned.candidates[i].identity != all);
  Facts facts;
  for (const auto& [canonical, request] : proposals.requests)
    facts[canonical] = pp::Rejected{pp::Resource::Code, 17000, 16384};
  facts[window] = pp::Verified{};
  facts[update] = pp::Verified{};
  auto split = choose(proposals, facts);
  const auto& ready = std::get<pp::Ready>(split.result);
  assert(ready.programs.size() == 3 && ready.switches == std::vector<size_t>({0, 1}));
  assert(split.candidates[ready.programs[0]].identity == window);
  assert(split.candidates[ready.programs[1]].identity == update && ready.programs[1] == ready.programs[2]);
  auto illegal = propose(streams, c, {true, false, true});
  assert(std::holds_alternative<pp::Infeasible>(choose(illegal, facts).result));
  facts[all] = pp::Verified{};
  auto joined = choose(proposals, facts);
  const auto& full = std::get<pp::Ready>(joined.result);
  assert(full.switches.empty());
  assert(std::get<pp::Ready>(choose(propose({}, c), {}).result).programs.empty());
  bool invalid = false;
  try { propose(streams, c, {true}); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
  auto foreign = proposals.stages[0].needs;
  foreign.profile = "foreign";
  invalid = false;
  try { c.request_json(foreign); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
  foreign = proposals.stages[0].needs;
  foreign.capabilities.insert("unknown");
  invalid = false;
  try { c.request_json(foreign); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
QUOTES
}
'''
        source = source.replace("SETUP", catalogue_setup(catalogue()))
        source = source.replace("ALL", cpp_string(encode([window, DwRequest(), OptimizerRequest()])))
        source = source.replace("WINDOW", cpp_string(encode([window])))
        source = source.replace("PAIR", cpp_string(encode([window, DwRequest()])))
        source = source.replace("UPDATE", cpp_string(encode([DwRequest(), OptimizerRequest()])))
        quotes = ["plain", 'quote"\\', "\b\f\n\r\t\x00\x1f\x7f", "ž😀"]
        source = source.replace("QUOTES", "\n".join(f'assert(program_stream::quote_json({cpp_string(value)}) == {cpp_string(json.dumps(value))});'
                                                   for value in quotes))
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "coordination.cpp", Path(folder) / "coordination"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"), "-I", str(root / "tests"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            if run.stderr:
                print(run.stderr, end="", file=sys.stderr)


if __name__ == "__main__":
    unittest.main()
