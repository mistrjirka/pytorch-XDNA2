#include "instruction_cache.h"
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>
#include <thread>

struct ShimBo {
  std::atomic<int>* releases;
};

extern "C" void shim_bo_free(ShimBo* bo) {
  ++*bo->releases;
  delete bo;
}

using instruction_cache::Candidate;
using instruction_cache::Record;
using instruction_cache::evict_completed;

std::shared_ptr<Record> record(std::atomic<int>& releases, uint64_t last) {
  auto result = std::make_shared<Record>();
  result->last = last;
  result->pieces.push_back({new ShimBo{&releases}, 4096, 1024});
  return result;
}

int main() {
  {
    std::atomic<int> own_releases{0}, peer_releases{0};
    auto own = record(own_releases, 1), peer = record(peer_releases, 2);
    std::vector<Candidate> candidates{{own, true}, {peer, true}};
    std::unique_lock<std::mutex> own_lock(own->mutex);
    std::promise<void> locked, release;
    auto released = release.get_future();
    std::thread worker([&] {
      std::lock_guard<std::mutex> busy(peer->mutex);
      locked.set_value();
      released.wait();
    });
    locked.get_future().wait();
    assert(!evict_completed(candidates, own.get()));
    assert(own_releases == 0 && peer_releases == 0);
    release.set_value();
    worker.join();
    assert(evict_completed(candidates, own.get()));
    assert(peer_releases == 1 && own_releases == 0);
    assert(!evict_completed(candidates, own.get()));
    own_lock.unlock();
    // The flush is still active, but its completed submission is reclaimable.
    assert(evict_completed(candidates, nullptr));
    assert(own_releases == 1);
    candidates.clear(); own.reset(); peer.reset();
    assert(own_releases == 1 && peer_releases == 1);
  }
  {
    std::atomic<int> active_releases{0}, idle_releases{0};
    auto active = record(active_releases, 1), idle = record(idle_releases, 100);
    std::vector<Candidate> candidates{{active, true}, {idle, false}};
    assert(evict_completed(candidates, nullptr));
    assert(idle_releases == 1 && active_releases == 0);
    // Duplicate handles must not try_lock the victim's already-held mutex.
    candidates = {{active, true}, {active, true}};
    assert(evict_completed(candidates, nullptr));
    assert(active_releases == 1);
  }
  {
    std::atomic<int> older_releases{0}, newer_releases{0};
    auto older = record(older_releases, 2), newer = record(newer_releases, 7);
    assert(evict_completed({{newer, true}, {older, true}}, nullptr));
    assert(older_releases == 1 && newer_releases == 0);
  }
  {
    std::atomic<int> releases{0};
    auto running = record(releases, 1);
    std::vector<std::shared_ptr<Record>> records{running};
    auto* address = running.get();
    for (int i = 0; i < 512; ++i) records.push_back(std::make_shared<Record>());
    assert(records.front().get() == address);
    records.clear();
    assert(releases == 0);  // the dispatch's stable handle still owns the BO
    running.reset();
    assert(releases == 1);
  }
  {
    std::atomic<int> releases{0};
    auto partial = record(releases, 1);
    partial->pieces.push_back({});
    assert(!partial->uploaded());
    assert(partial->has_buffers());
    assert(evict_completed({{partial, true}}, nullptr));
    assert(releases == 1 && !partial->has_buffers());
  }
  {
    std::atomic<int> releases{0};
    auto saved = record(releases, 1);
    using Identity = program_kernel::Identity;
    const auto image = Identity::compiled("image", "source", "request", "abi");
    saved->image = image;
    saved->sig = {1, 2, 3};
    assert(saved->can_replay(image, {1, 2, 3}));
    assert(!saved->can_replay(image, {1, 2, 4}));
    for (const auto& other : std::vector<Identity>{Identity::compiled("other", "source", "request", "abi"),
              Identity::compiled("image", "source2", "request", "abi"), Identity::compiled("image", "source", "request2", "abi"),
              Identity::compiled("image", "source", "request", "abi2"), Identity::compatibility("image")})
      assert(!saved->can_replay(other, {1, 2, 3}));
    saved->free();
    assert(!saved->image && !saved->can_replay(image, {1, 2, 3}));
  }
  std::cout << "instruction ownership and concurrent eviction OK\n";
}
