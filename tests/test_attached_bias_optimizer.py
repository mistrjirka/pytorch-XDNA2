"""Attached bias BOs must be ordered by their own dW producer, not by shape."""
from pathlib import Path
import subprocess
import tempfile


def test_three_attached_bias_writers_have_independent_order_and_pins():
    root = Path(__file__).resolve().parents[1]
    native = (root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
    start = native.index('bool attached_bias_ordered(')
    body = native[start:native.index('using GradientTransfer', start)]
    source = r'''
#include <algorithm>
#include <cassert>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>
struct Job {
  enum class State {Pending,Running,Done,Dropped};
  State state=State::Pending;
  bool err=false;
  std::mutex m;
};
using DeferredHostJob=Job;
struct Owner {};
struct DwBiasDeviceValue {std::shared_ptr<Job> computation;std::shared_ptr<Owner> owner;};
struct DwBatch {struct Item {std::shared_ptr<Job> job;std::shared_ptr<Owner> bias_pin;};std::vector<Item> items;};
''' + body + r'''
int main(){
  // Three separately owned encoder biases (B128, B64, B32), one rejected
  // because another writer is running; admitted writers may share a batch.
  DwBiasDeviceValue bias[3];
  for(auto& b:bias)b={std::make_shared<Job>(),std::make_shared<Owner>()};
  DwBatch host,state;
  for(const auto& b:bias)assert(!attached_bias_ordered(b,host,state));
  for(auto& b:bias)b.computation->state=Job::State::Running;
  host.items.push_back({bias[0].computation,bias[0].owner});
  state.items.push_back({bias[1].computation,bias[2].owner});
  assert(attached_bias_ordered(bias[0],host,state));
  assert(attached_bias_needs_prefix(bias[0],host,state));
  bool rejected=false;
  try {attached_bias_needs_prefix(bias[1],host,state);} catch(const std::runtime_error&) {rejected=true;}
  assert(rejected && !attached_bias_ordered(bias[1],host,state));
  assert(!attached_bias_ordered(bias[2],host,state));
  state.items[0].bias_pin=bias[1].owner;
  assert(attached_bias_ordered(bias[1],host,state));
  bias[2].computation->state=Job::State::Done;
  assert(attached_bias_ordered(bias[2],host,state));
  assert(!attached_bias_needs_prefix(bias[2],host,state));
  auto old=bias[0];  // an immutable old reader retains both job and BO
  bias[0]={std::make_shared<Job>(),std::make_shared<Owner>()};
  assert(!attached_bias_ordered(bias[0],host,state));
  assert(attached_bias_ordered(old,host,state));
  old.computation->state=Job::State::Done;old.computation->err=true;
  assert(!attached_bias_ordered(old,host,state));
}
'''
    with tempfile.TemporaryDirectory() as directory:
        exe = Path(directory)/'order'
        subprocess.run(['g++','-std=c++20','-x','c++','-','-o',str(exe)], input=source, text=True, check=True)
        subprocess.run([str(exe)], check=True)
