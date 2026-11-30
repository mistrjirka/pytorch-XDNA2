#pragma once

#include "adam_layout.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>
#include <unordered_map>

namespace bf16_gather {
constexpr size_t kLineWords=16, kMaxValues=256;
struct Copy { size_t source,target,values; };
struct Tile {
  std::vector<Copy> inputs;
  std::vector<uint16_t> indices;
  size_t data_first;
};

// The source owns physical word addresses. Gathering never interprets their
// payloads or guesses whether those words belong to state fields or rows.
template<class Words>
Tile gather_words(const Words& words,size_t source_words) {
  if(!source_words || words.empty() || words.size()>kMaxValues || words.size()%kLineWords)
    throw std::invalid_argument("a BF16 gather needs16..256 word indices");
  Tile result{{},{},32+words.size()};
  result.indices.reserve(words.size());
  std::unordered_map<size_t,size_t> lines;
  for(const auto& word:words) {
    if(!word) { result.indices.push_back(0xffff);continue; }
    if(*word>=source_words) throw std::invalid_argument("gather word is outside its source");
    const size_t first=*word/kLineWords*kLineWords;
    if(first>source_words || kLineWords>source_words-first)
      throw std::invalid_argument("gather line exceeds its source");
    auto [found,inserted]=lines.emplace(first,lines.size());
    if(inserted) result.inputs.push_back({first,result.data_first+found->second*kLineWords,kLineWords});
    result.indices.push_back(uint16_t(found->second*kLineWords+*word%kLineWords));
  }
  if(result.data_first+lines.size()*kLineWords>size_t(adam_layout::kInObj))
    throw std::invalid_argument("gathered words exceed the core input frame");
  return result;
}
template<class Window>
std::vector<Window> source_windows(std::vector<Copy> copies,size_t source_bytes,size_t region) {
  if(!region || source_bytes%2) throw std::invalid_argument("invalid gather source envelope");
  std::stable_sort(copies.begin(),copies.end(),[](const auto& a,const auto& b){return a.source<b.source;});
  std::vector<Window> result;
  for(const auto& part:copies) {
    if(!part.values || part.source>source_bytes/2 || part.values>source_bytes/2-part.source || part.values>region/2)
      throw std::invalid_argument("gather copy exceeds its source envelope");
    const size_t end=(part.source+part.values)*2;
    if(result.empty() || end-result.back().view.offset>region)
      result.push_back({{part.source*2,part.values*2},{}});
    auto& window=result.back();window.view.bytes=std::max(window.view.bytes,end-window.view.offset);
    window.copies.push_back(part);
  }
  return result;
}
} // namespace bf16_gather
