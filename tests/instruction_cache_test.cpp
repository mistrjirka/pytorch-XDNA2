#include "instruction_cache.h"
#include "instruction_templates.h"
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>

struct ShimKernel {};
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
    using namespace instruction_cache;
    constexpr size_t piece_words = 1024;
    constexpr size_t piece_bytes = piece_words * sizeof(uint32_t);
    ResidentBudget budget(2 * piece_bytes);
    auto replay = std::make_shared<Record>(&budget);
    std::atomic<int> releases{0};
    auto image = program_kernel::Identity::compatibility("one");
    std::vector<std::vector<uint64_t>> bindings{{1},{2},{3}};
    std::map<ShimBo*, uint32_t> contents;
    auto allocate = [&](size_t bytes) { assert(bytes == piece_bytes); return new ShimBo{&releases}; };
    size_t validations=0, uploads=0, hits=0, dispatched=0;
    std::vector<ReplayMiss> misses;
    auto dispatch = [&] {
      dispatched=0; misses.clear();
      assert(dispatch_replay(*replay, image, {piece_words,piece_words,piece_words}, bindings,
        [&](size_t){ ++validations; },
        [&](size_t index){ return std::vector<uint32_t>(piece_words, uint32_t(bindings[index][0])); },
        allocate, allocate,
        [&](ShimBo* bo,const auto& words){ ++uploads; contents[bo]=words.at(0); },
        [&](const Piece& piece){ assert(piece.words==piece_words && contents.at(piece.bo)==bindings.at(dispatched++)[0]); },
        [&](ReplayMiss reason){ misses.push_back(reason); }, hits));
      assert(dispatched==3 && budget.used()==2*piece_bytes);
    };
    dispatch();
    assert(hits==0 && uploads==3 && validations==3 && misses[0]==ReplayMiss::EmptyRecord);
    dispatch();
    assert(hits==2 && uploads==4 && validations==3 && misses==std::vector{ReplayMiss::Rolling});
    assert(evict_completed({{replay,false}},nullptr) && budget.used()==piece_bytes);
    dispatch();
    assert(hits==1 && uploads==6 && misses[0]==ReplayMiss::PressureEviction);
    bindings[0][0]=4;
    dispatch();
    assert(hits==1 && uploads==8 && validations==4 && misses[0]==ReplayMiss::BindingMismatch);
    image=program_kernel::Identity::compatibility("two");
    dispatch();
    assert(hits==0 && uploads==11 && validations==7 && misses[0]==ReplayMiss::Image);
    replay.reset();
    assert(budget.used()==0);
    std::cout << "bounded piece replay OK\n";
  }
  {
    using namespace instruction_cache;
    ResidentBudget budget(32);
    Record replay(&budget);
    auto image=program_kernel::Identity::compatibility("repeat");
    std::atomic<int> releases{0};
    auto* release_count=&releases;
    auto allocate=[&](size_t){ return new ShimBo{release_count}; };
    size_t hits=0, uploads=0, runs=0, builds=0;
    auto dispatch=[&] {
      assert(dispatch_replay(replay,image,{4,4},{{1},{2}},[](size_t){},
          [&](size_t){++builds;return std::vector<uint32_t>(4);},allocate,allocate,
          [&](ShimBo*,const auto&){++uploads;},[&](const auto&){++runs;},[](ReplayMiss){},hits));
    };
    dispatch(); assert(hits==0 && uploads==2 && builds==2 && runs==2);
    dispatch(); assert(hits==2 && uploads==2 && builds==2 && runs==4);
    replay.free();
  }
  {
    using instruction_cache::Templates;
    auto a = std::make_shared<const Templates::Words>(4, 1);
    auto b = std::make_shared<const Templates::Words>(4, 2);
    auto c = std::make_shared<const Templates::Words>(4, 3);
    Templates templates(2 * a->capacity() * sizeof(uint32_t));
    auto active = templates.remember("abi:a", std::move(a));
    templates.remember("abi:b", b);
    assert(templates.find("abi:a") == active);  // b is now the idle LRU
    templates.remember("abi:c", c);
    assert(!templates.find("abi:b") && templates.find("abi:a") == active);
    templates.remember("abi:b", b);
    templates.remember("abi:d", b);
    assert(!templates.find("abi:a") && active->at(0) == 1);  // eviction does not revoke the lease
    assert(templates.bytes() == 2 * b->capacity() * sizeof(uint32_t));
    auto oversized = std::make_shared<const Templates::Words>(1024, 9);
    assert(templates.remember("abi:large", oversized) == oversized && !templates.find("abi:large"));
  }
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
    // Drive the real context-cache pressure path with the real completed
    // instruction-record evictor, not a boolean-only eviction stub.
    std::atomic<int> current_releases{0}, busy_releases{0}, idle_releases{0};
    auto current=record(current_releases,1), busy=record(busy_releases,2), idle=record(idle_releases,3);
    std::vector<Candidate> candidates{{current,true},{busy,true},{idle,true}};
    std::unique_lock<std::mutex> current_lock(current->mutex);
    std::promise<void> locked, release;
    auto released=release.get_future();
    std::thread worker([&] {
      std::lock_guard<std::mutex> guard(busy->mutex);
      locked.set_value();
      released.wait();
    });
    locked.get_future().wait();
    int attempts=0;
    program_kernel::Cache cache([&](const auto& identity) -> program_kernel::Lease {
      ++attempts;
      if(identity.image=="no-victim" || idle_releases.load()==0)
        throw program_kernel::InstructionPressure("original pressure");
      return std::make_shared<ShimKernel>();
    }, [&] { return evict_completed(candidates,current.get()); });
    auto lease=cache.acquire(program_kernel::Identity::compatibility("with-victim"));
    assert(lease && attempts==2 && idle_releases==1);
    assert(current_releases==0 && busy_releases==0 && !idle->has_buffers());
    try {
      cache.acquire(program_kernel::Identity::compatibility("no-victim"));
      assert(false);
    } catch(const program_kernel::InstructionPressure& e) {
      assert(std::string(e.what())=="original pressure");
    }
    // The in-flight context lease is protected, and neither locked record is
    // sacrificed when the evictor finds no completed victim.
    assert(attempts==3 && cache.retire_idle()==0);
    assert(current_releases==0 && busy_releases==0);
    release.set_value();
    worker.join();
    current_lock.unlock();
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
    saved->stream_uploads=true;
    assert(!saved->can_replay(image,{1,2,3}));
    saved->stream_uploads=false;
    assert(!saved->can_replay(image, {1, 2, 4}));
    for (const auto& other : std::vector<Identity>{Identity::compiled("other", "source", "request", "abi"),
              Identity::compiled("image", "source2", "request", "abi"), Identity::compiled("image", "source", "request2", "abi"),
              Identity::compiled("image", "source", "request", "abi2"), Identity::compatibility("image")})
      assert(!saved->can_replay(other, {1, 2, 3}));
    saved->free();
    assert(!saved->image && !saved->can_replay(image, {1, 2, 3}));
  }
  {
    using instruction_cache::Piece;
    const std::vector<std::vector<uint32_t>> chunks{{1,1,1,1},{2,2,2,2},{3,3,3,3}};
    std::atomic<int> releases{0},uploads{0};
    std::atomic<bool> running{false};
    size_t used=0,budget=64,allocations=0;
    std::map<ShimBo*,size_t> sizes;
    std::map<ShimBo*,std::vector<uint32_t>> contents;
    auto allocate=[&](size_t bytes)->ShimBo* {
      if(bytes>budget-used)return nullptr;
      auto* buffer=new ShimBo{&releases};sizes[buffer]=bytes;used+=bytes;++allocations;
      return buffer;
    };
    auto release=[&](ShimBo* buffer) {used-=sizes.at(buffer);sizes.erase(buffer);contents.erase(buffer);shim_bo_free(buffer);};
    auto upload=[&](ShimBo* buffer,const std::vector<uint32_t>& words) {
      assert(!running && words.size()*4<=sizes.at(buffer));contents[buffer]=words;++uploads;
    };
    std::vector<Piece> pieces;bool streaming=false;
    assert(instruction_cache::prepare_instruction_uploads(pieces,streaming,chunks,allocate,release,upload));
    assert(!streaming && used==48 && uploads==3);
    int expected=1;
    instruction_cache::dispatch_instructions(pieces,streaming,chunks,upload,[&](const Piece& piece){
      assert(contents.at(piece.bo)==chunks.at(size_t(expected-1)) && piece.words==4);++expected;
    });
    assert(expected==4 && uploads==3);
    for(auto& piece:pieces)release(piece.bo);
    pieces.clear();budget=32;uploads=0;
    assert(instruction_cache::prepare_instruction_uploads(pieces,streaming,chunks,allocate,release,upload));
    assert(streaming && pieces.size()==1 && used==16 && pieces[0].words==0);
    const size_t before=allocations;
    assert(instruction_cache::prepare_instruction_uploads(pieces,streaming,chunks,allocate,release,upload));
    assert(allocations==before && used==16);
    uploads=0;expected=1;
    std::promise<void> entered,finish;auto finished=finish.get_future();
    std::thread worker([&]{
      instruction_cache::dispatch_instructions(pieces,streaming,chunks,upload,[&](const Piece& piece){
        running=true;
        assert(contents.at(piece.bo)==chunks.at(size_t(expected-1)) && piece.words==4);
        if(expected==1){entered.set_value();finished.wait();}
        ++expected;running=false;
      });
    });
    entered.get_future().wait();assert(uploads==1);finish.set_value();worker.join();
    assert(expected==4 && uploads==3 && used==16);
    const std::vector<std::vector<uint32_t>> small{{7,7}};
    assert(instruction_cache::prepare_instruction_uploads(pieces,streaming,small,allocate,release,upload));
    assert(!streaming && pieces[0].words==2);
    for(auto& piece:pieces)release(piece.bo);
    pieces.clear();budget=8;
    assert(!instruction_cache::prepare_instruction_uploads(pieces,streaming,chunks,allocate,release,upload));
    assert(used==0 && streaming && !pieces[0].bo);
    budget=32;
    assert(instruction_cache::prepare_instruction_uploads(pieces,streaming,chunks,allocate,release,upload));
    assert(used==16);
    for(auto& piece:pieces)release(piece.bo);
    pieces.clear();streaming=false;budget=64;
    bool rejected=false;
    try {instruction_cache::prepare_instruction_uploads(pieces,streaming,chunks,allocate,release,
            [](ShimBo*,const auto&){throw std::runtime_error("upload");});}
    catch(const std::runtime_error&){rejected=true;}
    assert(rejected && pieces[0].words==0);
    for(auto& piece:pieces)if(piece.bo)release(piece.bo);
    assert(used==0 && sizes.empty());
  }
  std::cout << "instruction ownership, bounded uploads and concurrent eviction OK\n";
}
