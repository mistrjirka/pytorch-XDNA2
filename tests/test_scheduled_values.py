"""Only requested values stay owned, until their last scheduled consumer."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ScheduledValuesTest(unittest.TestCase):
    def test_publication_demand_and_last_use(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "scheduled_values.h"
#include "deferred_batches.h"
#include "deferred_jobs.h"
#include <cassert>
#include <memory>
#include <utility>
struct Resource {
  int& destroyed;
  explicit Resource(int& value) : destroyed(value) {}
  ~Resource() { ++destroyed; }
};
struct Value { std::shared_ptr<Resource> owner; };
int main() {
  {
    using namespace deferred_batches;
    const Demand demand({4,0,2,0}, {2,0});
    assert(demand.classify(0) == Disposition::Planned && demand.classify(2) == Disposition::Planned);
    assert(demand.classify(4) == Disposition::Later);
    assert(demand.classify(99) == Disposition::External && demand.classify(std::nullopt) == Disposition::External);
    assert(Demand({},{}).classify(0) == Disposition::External);
    bool rejected = false;
    try { Demand({0},{1}); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    const Bound bound(demand,{9,0,9});
    assert(bound.classify(99,9) == Disposition::External);
    assert(bound.classify(std::nullopt,0) == Disposition::External);
    assert(bound.classify(99,8) == Disposition::Unrequested);
    assert(bound.classify(4,9) == Disposition::Later);
    assert(bound.classify(0,8) == Disposition::Planned);
    const auto known = deferred_jobs::merge({deferred_jobs::Known{{{3,2},{0,0}}}, deferred_jobs::Known{{{0,0},{2,2}}}});
    const auto& jobs = std::get<deferred_jobs::Known>(known).jobs;
    assert(jobs.size() == 3 && jobs[0].id == 0 && jobs[1].id == 2 && jobs[2].id == 3);
    assert(!deferred_jobs::matches_producers(known, [](uint64_t node) { return node == 0; }));
    assert(deferred_jobs::matches_producers(known, [](uint64_t node) { return node == 0 || node == 2; }));
    assert(!deferred_jobs::matches_producers(deferred_jobs::Known{}, [](uint64_t) { return true; }));
    assert(!deferred_jobs::matches_producers(deferred_jobs::Known{{{9,std::nullopt}}}, [](uint64_t) { return true; }));
    rejected = false;
    try { deferred_jobs::merge({deferred_jobs::Known{{{0,0},{0,1}}}}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    assert(std::holds_alternative<deferred_jobs::Opaque>(deferred_jobs::merge({known,deferred_jobs::Opaque{}})));
    assert(std::get<deferred_jobs::Known>(deferred_jobs::merge({})).jobs.empty());
  }
  using Key = std::pair<size_t,size_t>;
  scheduled_values::Store<Key, Value> values;
  int destroyed = 0;
  const Key first{3,0}, future{8,0};
  values.require(first, 4);
  values.require(first, 4);
  values.require(first, 9);
  values.require(future, 9);
  assert(values.wanted(first) && !values.find(first));
  assert(!values.publish({2,0}, Value{std::make_shared<Resource>(destroyed)}));
  assert(destroyed == 1);
  auto resource = std::make_shared<Resource>(destroyed);
  std::weak_ptr<Resource> weak = resource;
  assert(values.publish(first, Value{std::move(resource)}));
  assert(!resource && !weak.expired() && values.find(first));
  assert(!values.publish(first, Value{std::make_shared<Resource>(destroyed)}));
  assert(destroyed == 2 && values.find(first)->owner == weak.lock());
  values.complete(4);
  assert(!weak.expired() && values.wanted(first));
  values.complete(4);
  values.complete(123);
  assert(!weak.expired());
  values.complete(9);
  assert(weak.expired() && destroyed == 3);
  assert(!values.wanted(first) && !values.find(first) && !values.wanted(future));
  assert(!values.publish(first, Value{std::make_shared<Resource>(destroyed)}));
  assert(destroyed == 4);
  values.require(first, 10);
  assert(values.wanted(first) && !values.find(first));
  values.complete(10);
  assert(!values.wanted(first));
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "values.cpp", Path(folder) / "values"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
