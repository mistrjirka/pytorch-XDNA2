// COMMON original-event image-root contraction. Every arithmetic matrix and
// every transport window remains bounded independently of its logical root.
namespace image_linear_exec {
using namespace chain_exec;
const ExecutorContract contract{"image Linear","npu_image_linear.metadata","npu_image_linear.prepare","npu_image_linear",[]{return true;}};
struct Exec final:ExecBase {
  using Op=image_linear::Direction;
  struct Source {
    size_t argument;
    step_graph::Read read;
    enum Kind { Rows, Field, Canonical, External } kind=External;
    std::optional<window_inputs::RowStorage> rows;
    std::optional<step_graph::Tensor> row_view;
    std::optional<row_declarations::Reference> row_source;
    std::optional<allocation_version::Stamp> boundary_stamp;
    std::optional<field_gradient_layout::Source> field;
    std::optional<state_field_view::View> view;
    size_t bytes=0;
    size_t word(int64_t logical)const {
      if(logical<0 || logical>=image_linear::elements(read.view))
        throw std::invalid_argument("image Linear read exceeds its declared value");
      if(kind==Field)return field->word(view->storage_index(logical));
      if(kind==Canonical || kind==External)return size_t(logical);
      if(!row_view || row_view->sizes.size()!=4 || !rows)throw std::invalid_argument("image Linear rows have no independent image");
      const auto& s=row_view->sizes;const auto x=logical%s[3];logical/=s[3];const auto y=logical%s[2];logical/=s[2];
      const auto c=logical%s[1],b=logical/s[1];
      return size_t(row_copy::pixel(*rows,{s[0],s[1],s[2],s[3]},b,c,y,x)/2);
    }
  };
  struct Buffer {
    size_t bytes;
    std::vector<uint16_t> controls;
    std::shared_ptr<Conv3x3wPacked> owner;
    uint64_t base=0;
    // Borrowed only from a checked canonical tensor in versions.
    ShimBo* canonical=nullptr;
  };
  struct Ref {size_t buffer;uint64_t offset;};
  struct Action {size_t recipe;std::map<int,std::vector<Ref>> bindings;};
  struct Word {size_t buffer,word;};
  struct Raw {image_linear::Tile tile;size_t buffer;dw_output_layout::Pass output;};
  size_t node;
  image_linear::Plan plan;
  std::vector<Source> sources;
  std::vector<Buffer> buffers;
  std::vector<Action> actions;
  program_stream::StreamList recipes;
  std::map<std::string,size_t> recipe_by_key;
  std::vector<Raw> raw;
  std::vector<std::pair<at::Tensor,allocation_version::Stamp>> versions;
  std::vector<std::shared_ptr<const adam_engine::StateFieldValue>> fields;
  std::vector<PublishedRowSource> rows_keep;
  std::optional<Grid> grid;
  std::optional<window_inputs::OutputBuffer> row_output;
  size_t destination=0,controls=0,frames=0,packed=0,packed_bias=0,weight_q=0;
  std::optional<size_t> bias_ones;
  std::map<std::pair<bool,int64_t>,size_t> operands;
  std::vector<size_t> raw_slots;
  Exec(size_t event,image_linear::Plan value,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(order,1,image_linear_exec::contract,std::move(flow)),node(event),plan(std::move(value)){}
  size_t add_buffer(size_t bytes,std::vector<uint16_t> controls={}) {
    if(!bytes || bytes>uint64_t(INT64_MAX))throw std::invalid_argument("image Linear private extent overflow");
    buffers.push_back({bytes,std::move(controls),{},0});return buffers.size()-1;
  }
  void action(std::string family,std::string key,std::string args,std::map<int,std::vector<Ref>> bindings) {
    auto& cat=program_stream::catalogue();
    auto canonical=cat.submission_key(family,key);
    const auto [entry,first]=recipe_by_key.try_emplace(canonical,recipes.size());
    if(first)recipes.push_back({family,std::move(canonical),{},{},std::make_shared<const std::string>(std::move(args))});
    else TORCH_CHECK(recipes.at(entry->second).compiler_arguments()==args,"image Linear recipe key collision: ",canonical);
    program_stages.emplace_back(cat.select(family,std::nullopt).needs);
    actions.push_back({entry->second,std::move(bindings)});
  }
  // Split long descriptors too: Linux exec argument limits are not a new
  // authority to overrun the existing checked physical stream contract.
  void copy(size_t source,size_t target,const row_copy::Plan& plan,uint64_t from=0,uint64_t to=0) {
    std::vector<row_copy::Rectangle> rectangles;
    for(const auto& p:plan.copies) {
      if(p.count==1 && !rectangles.empty() && rectangles.back().width==p.width) {
        auto& last=rectangles.back();
        const auto source_step=p.source-last.source,target_step=p.target-last.target;
        if(last.count==1 && source_step>=last.width && target_step>=last.width) {
          last.source_step=source_step;last.target_step=target_step;++last.count;continue;
        }
        if(last.count*last.source_step==source_step && last.count*last.target_step==target_step) {
          ++last.count;continue;
        }
      }
      rectangles.push_back(p);
    }
    // A strided BYTE shim BD cannot encode an inner wrap above 1023.
    // Split only wide repeated spans; the fragments cover disjoint columns
    // of the same rows and retain both original row strides.
    constexpr int64_t max_wrap_bytes=1020; // four-byte-aligned DMA transfers
    std::vector<row_copy::Rectangle> bounded;
    for(const auto& p:rectangles) {
      if(p.count==1 || p.width<=max_wrap_bytes) {
        bounded.push_back(p);
        continue;
      }
      for(int64_t column=0;column<p.width;column+=max_wrap_bytes)
        bounded.push_back({p.source+column,p.target+column,std::min(max_wrap_bytes,p.width-column),
                           p.count,p.source_step,p.target_step});
    }
    rectangles=std::move(bounded);
    for(size_t first=0;first<rectangles.size();first+=256) {
      const auto end=std::min(rectangles.size(),first+256);
      int64_t src=INT64_MAX,dst=INT64_MAX,src_end=0,dst_end=0;
      for(size_t i=first;i<end;++i) {
        const auto& p=rectangles[i];
        src=std::min(src,p.source);dst=std::min(dst,p.target);
        src_end=std::max(src_end,p.source+(p.count-1)*p.source_step+p.width);
        dst_end=std::max(dst_end,p.target+(p.count-1)*p.target_step+p.width);
      }
      row_copy::Plan piece{size_t(src_end-src),size_t(dst_end-dst),{}};
      for(size_t i=first;i<end;++i) {
        const auto& p=rectangles[i];
        piece.add(p.source-src,p.target-dst,p.width,p.count,p.source_step,p.target_step);
      }
      action("parameter_pack",piece.key(),piece.args(),{{0,{{source,from+src}}},{2,{{target,to+dst}}}});
    }
  }
  bool prepare_metadata()override {
    const auto& r=plan.root;
    if(plan.direction==Op::Forward || plan.direction==Op::InputGradient) {
      const auto shape=plan.direction==Op::Forward?std::array<int64_t,4>{r.image[0],r.outputs,1,1}:r.image;
      grid.emplace(shape[0],shape[2],shape[3]);
      if(grid->groups>R::kMaxGroups)return skip("image Linear output grid exceeds existing row publication");
      row_output=grid->output_plan(grid->conv_groups(shape[1])*R::kGroupOutRows,shape[1]);
    }
    const size_t count=plan.direction==Op::BiasGradient?1:2;
    for(size_t argument=0;argument<count;++argument) {
      const auto* read=provenance->read(node,argument);if(!read)return skip("image Linear lacks a declared read");
      sources.push_back({argument,*read});buffers.push_back({0,{},{},0});
    }
    if(plan.bias) {
      const auto* read=provenance->read(node,2);if(!read)return skip("image Linear bias lacks a declared read");
      sources.push_back({2,*read});buffers.push_back({0,{},{},0});
    }
    return true;
  }
  void declare_values(row_declarations::Table& table)const override {
    if(row_output)if(auto view=output_view(node,0))
      table.declare({node,0},{*view,{node,row_output->rows,row_output->blocks,forward_row_values::Identity{}}});
  }
  void require_saved_sources(SavedSources& store,size_t consumer,size_t)const override {
    for(const auto& source:sources)
      if(source.row_source)store.require(*source.row_source,consumer);
  }
  // One address owns payload halfwords. Controls never contain their values.
  Word source_word(size_t source,int64_t logical)const{return {source,sources.at(source).word(logical)};}
  void run_frames(size_t input,size_t output,size_t count,bool raw_values,bool bias) {
    const auto n=std::to_string(count),r=std::to_string(int(raw_values)),b=std::to_string(int(bias));
    action("parameter_pack","linear_n"+n+"_r"+r+"_b"+b,
        " --linear-frames "+n+" --linear-raw "+r+" --linear-bias "+b,
        {{0,{{input,0}}},{2,{{output,0}}}});
  }
  // Return packed BF16 results. Raw pairs stay paired in aligned envelopes;
  // all gathers are genuine DMA from independently bounded source owners.
  size_t gather(const std::vector<std::optional<Word>>& values,bool raw_values=false,
                const std::vector<std::optional<Word>>& bias={}) {
    if(values.empty() || values.size()>8192 || (!bias.empty() && bias.size()!=values.size()))
      throw std::invalid_argument("image Linear gather exceeds one pack dispatch");
    // Accumulate compact geometry-only controls in one owner; device DMA
    // installs the next 32 headers in the reused frames before the gather.
    // A separate bias result survives reuse of frames for the raw extraction.
    const auto bias_values=bias.empty()?std::nullopt:std::optional<size_t>{gather(bias,false,{})};
    const auto output=raw_values?packed:packed_bias;
    const auto input=frames;
    auto& headers=buffers[controls].controls;
    const auto header_start=headers.size();
    constexpr size_t header_words=32*288;
    headers.resize(header_start+header_words,0);
    const auto count=(values.size()+255)/256;
    std::map<size_t,std::vector<bf16_gather::Copy>> copies;
    for(size_t frame=0;frame<32;++frame) {
      auto* h=headers.data()+header_start+frame*288;h[28]=raw_values?(bias.empty()?4:7):3;
      std::fill(h+32,h+288,uint16_t(0xffff));
      std::map<std::pair<size_t,size_t>,size_t> lines;
      for(size_t lane=0;lane<256 && frame*256+lane<values.size();++lane) {
        const auto& word=values[frame*256+lane];if(!word)continue;
        const auto source_bytes=buffers.at(word->buffer).bytes;
        const bool canonical=word->buffer<sources.size() && sources[word->buffer].kind==Source::Canonical;
        size_t line, width=bf16_gather::kLineWords;
        if(canonical && !raw_values) {
          // The canonical BO has no promised padding. Its last line is a
          // checked word-aligned short transfer; unused frame lanes are never indexed.
          if(word->word>=source_bytes/2 || source_bytes%4)
            throw std::invalid_argument("image Linear canonical lane is outside its declared BO");
          line=word->word/width*width;
          width=std::min(width,source_bytes/2-line);
        } else line=image_linear::source_line(word->word,source_bytes,raw_values);
        auto [entry,inserted]=lines.emplace(std::make_pair(word->buffer,line),lines.size());
        if(inserted)copies[word->buffer].push_back({line,(frame+1)*5120+288+entry->second*16,width});
        h[32+lane]=uint16_t(entry->second*16+word->word%16);
      }
      if(288+lines.size()*16>4864)throw std::invalid_argument("image Linear raw gather overlaps logical bias");
    }
    row_copy::Plan header_copy{header_words*2,buffers[input].bytes,{}};
    header_copy.add(0,5120*2,288*2,32,288*2,5120*2);
    copy(controls,input,header_copy,header_start*2);
    for(auto& [buffer,parts]:copies) {
      const auto windows=bf16_gather::source_windows<state_rows::SourceWindow>(std::move(parts),buffers[buffer].bytes,size_t(1)<<28);
      for(const auto& window:windows) {
        row_copy::Plan transfer{window.view.bytes,buffers[input].bytes,{}};
        for(const auto& part:window.copies)transfer.add(int64_t(part.source*2-window.view.offset),int64_t(part.target*2),
            int64_t(part.values*2),1,int64_t(part.values*2),int64_t(part.values*2));
        copy(buffer,input,transfer,window.view.offset);
      }
    }
    if(bias_values) {
      row_copy::Plan transfer{buffers[*bias_values].bytes,buffers[input].bytes,{}};
      transfer.add(0,(5120+4864)*2,512,32,512,5120*2);
      copy(*bias_values,input,transfer);
    }
    run_frames(input,output,count,raw_values,!bias.empty());return output;
  }
  void stitch(size_t source,size_t target,const std::vector<size_t>& destinations) {
    image_linear::check_pairs(destinations,buffers[source].bytes,buffers[target].bytes);
    std::vector<bf16_gather::Copy> parts;
    for(size_t i=0;i<destinations.size();i+=2) {
      if(!parts.empty() && parts.back().source+parts.back().values==destinations[i] &&
          parts.back().target+parts.back().values==i)parts.back().values+=2;
      else parts.push_back({destinations[i],i,2});
    }
    const auto windows=bf16_gather::source_windows<state_rows::SourceWindow>(std::move(parts),buffers[target].bytes,size_t(1)<<28);
    for(const auto& window:windows) {
      row_copy::Plan transfer{buffers[source].bytes,window.view.bytes,{}};
      for(const auto& part:window.copies)transfer.add(int64_t(part.target*2),int64_t(part.source*2-window.view.offset),
          int64_t(part.values*2),1,int64_t(part.values*2),int64_t(part.values*2));
      copy(source,target,transfer,0,window.view.offset);
    }
  }
  // Materialize one bounded canonical reduction raster from real row/field
  // sources. It is a private DMA buffer, never a forged published Rows value.
  size_t operand(const image_linear::Tile& tile,bool second,int64_t channels) {
    const auto stride=channels<=64?64:128;
    const auto key=std::make_pair(second,stride);
    auto found=operands.find(key);
    if(found==operands.end())found=operands.emplace(key,add_buffer(size_t(plan.reduction.rows*stride*2))).first;
    const auto output=found->second;
    std::vector<std::optional<Word>> values;
    std::vector<size_t> targets;
    auto flush=[&](){if(values.empty())return;const auto packed=gather(values);stitch(packed,output,targets);values.clear();targets.clear();};
    for(int64_t r=0;r<plan.reduction.values;++r) {
      const auto physical=plan.reduction.physical(r);
      for(int64_t c=0;c<stride;++c) {
        std::optional<Word> word;
        if(c<channels) {
          if(plan.direction==Op::Forward) {
            if(plan.root.columns.original_column(r))word=second?source_word(1,plan.weight_index(tile.output+c,r)):
                source_word(0,plan.image_index(tile.batch+c,r));
          } else if(plan.direction==Op::InputGradient) {
            if(second) {const auto q=tile.q+c;if(plan.root.columns.original_column(q))word=source_word(1,plan.weight_index(r,q));}
            else word=source_word(0,(tile.batch+c)*plan.root.outputs+r);
          } else if(plan.direction==Op::WeightGradient) {
            if(second)word=source_word(0,r*plan.root.outputs+tile.output+c);
            else {const auto q=tile.q+c;if(plan.root.columns.original_column(q))word=source_word(1,plan.image_index(r,q));}
          } else {
            if(!second)throw std::invalid_argument("image Linear dbias must bind its unit operand separately");
            word=source_word(0,r*plan.root.outputs+tile.output+c);
          }
        }
        values.push_back(word);targets.push_back(size_t(physical*stride+c));
        if(values.size()==8192)flush();
      }
    }
    flush();return output;
  }
  Word raw_word(int64_t logical)const {
    const auto& root=plan.root;const auto columns=root.columns.logical_columns();
    size_t index;int64_t ci,co;
    if(plan.direction==Op::Forward) {
      const auto b=logical/root.outputs,o=logical%root.outputs;
      index=size_t(o/128);ci=b%64;co=o%128;
    } else if(plan.direction==Op::InputGradient) {
      const auto b=logical/columns,q=root.columns.physical_column(logical%columns);
      index=size_t(q/128);ci=b%64;co=q%128;
    } else if(plan.direction==Op::WeightGradient) {
      const auto o=logical/columns,q=root.columns.physical_column(logical%columns);
      return {weight_q,size_t((o%128)*root.columns.physical_columns()+q)};
    } else {index=0;ci=0;co=logical%128;}
    const auto& tile=raw.at(index);
    const auto& t=tile.tile;
    const auto band=plan.direction==Op::Forward || plan.direction==Op::InputGradient?logical/(plan.direction==Op::Forward?root.outputs:columns)/64:logical/128;
    if(plan.band(t)!=band || plan.slot(t)!=int64_t(index) || ci>=tile.output.input_channels() ||
        co>=(plan.direction==Op::InputGradient?t.columns:t.outputs))
      throw std::invalid_argument("image Linear raw writer differs from its logical tile");
    const auto source=tile.output.source_index((co*tile.output.input_channels()+ci)*9+4);
    if(!source)throw std::invalid_argument("image Linear disjoint root has an absent raw writer");
    return {tile.buffer,size_t(*source)*2};
  }
  // dW tiles write disjoint q-ordered lanes into one band-owned BF16
  // buffer. Invert to j only after the full band: adjacent j lanes often
  // belong to different q tiles but must be published as one DMA word.
  // No BF16 partial reduction or arithmetic follows this single narrowing.
  void extract_weight_tile(const image_linear::Tile& tile,size_t buffer,const dw_output_layout::Pass& output) {
    std::vector<std::optional<Word>> values;
    std::vector<size_t> targets;
    const auto flush=[&] {
      if(values.empty())return;
      const auto narrow=gather(values,true);
      stitch(narrow,weight_q,targets);values.clear();targets.clear();
    };
    const auto stride=plan.root.columns.physical_columns();
    for(int64_t o=0;o<tile.outputs;++o)for(int64_t c=0;c<tile.columns;++c) {
      const auto word=output.source_index((o*tile.columns+c)*9+4);
      if(!word)throw std::invalid_argument("image Linear dW tile has an absent raw center writer");
      values.push_back(Word{buffer,size_t(*word)*2});
      targets.push_back(size_t(o*stride+tile.q+c));
      if(values.size()==8192)flush();
    }
    flush();
  }
  void compile_geometry() {
    if(plan.direction==Op::BiasGradient)bias_ones=add_buffer(size_t(plan.reduction.rows*64*2));
    controls=add_buffer(1); // extent is fixed after all geometry-only headers
    frames=add_buffer(33*5120*2);
    packed=add_buffer(32*512);
    packed_bias=add_buffer(32*512);
    if(plan.direction==Op::WeightGradient)
      weight_q=add_buffer(size_t(adam_layout::layout_product(plan.root.columns.physical_columns(),256)));
    if(row_output)destination=add_buffer(row_output->rows.bytes);
    else {
      const auto count=plan.direction==Op::WeightGradient?plan.root.parameters():plan.root.outputs;
      destination=add_buffer(size_t((count-1)/1024+1)*5120*2);
    }
    std::optional<int64_t> current_band;
    size_t reusable=0;
    plan.tiles([&](const auto& tile) {
      const auto band=plan.band(tile);
      const bool first=!current_band || band!=*current_band;
      if(first) {
        if(current_band)assemble_band(*current_band);
        raw.clear();current_band=band;
      }
      const int64_t cin=plan.direction==Op::WeightGradient?tile.columns:plan.direction==Op::BiasGradient?1:tile.batches;
      const int64_t cout=plan.direction==Op::InputGradient?tile.columns:tile.outputs;
      size_t x,d;
      if(plan.direction==Op::WeightGradient) {
        if(first)reusable=operand(tile,true,cout);
        x=operand(tile,false,cin);d=reusable;
      } else {
        if(first && !bias_ones)reusable=operand(tile,false,cin);
        x=bias_ones.value_or(reusable);d=operand(tile,true,cout);
      }
      if(raw_slots.size()==raw.size())raw_slots.push_back(add_buffer(dw_output_layout::pass_values*4));
      const auto result=raw_slots.at(raw.size());
      const auto xs=cin<=64?64:128,ds=cout<=64?64:128;
      const dw_stream::Recipe recipe{plan.reduction.groups,66,(cin+63)/64,(cout+63)/64,false};
      const auto passes=dw_stream::describe(recipe,{dw_stream::DirectRows{xs},dw_stream::DirectRows{ds}});
      if(passes.size()!=1)throw std::invalid_argument("image Linear tile escaped one bounded DW pass");
      const auto& stream=passes.front();
      action("conv3x3w_dw",stream.first,stream.second,{{0,{{x,0}}},{1,{{d,0}}},{2,{{result,0}}}});
      std::array<dw_output_layout::Column,6> columns;
      for(int64_t col=0;col<6;++col)columns[size_t(col)]={col/3*64,col%3};
      dw_output_layout::Pass output{cin,cout,0,columns};
      if(plan.direction==Op::WeightGradient)extract_weight_tile(tile,result,output);
      else raw.push_back({tile,result,std::move(output)});
    });
    if(current_band)assemble_band(*current_band);
    buffers[controls].bytes=buffers[controls].controls.size()*2;
  }
  void assemble_band(int64_t band) {
    std::vector<std::optional<Word>> values,bias;
    std::vector<size_t> targets;
    auto flush=[&](){if(values.empty())return;
      const auto output=gather(values,plan.direction!=Op::WeightGradient,bias);
      stitch(output,destination,targets);values.clear();bias.clear();targets.clear();};
    if(row_output) {
      const auto& root=plan.root;const auto shape=plan.direction==Op::Forward?std::array<int64_t,4>{root.image[0],root.outputs,1,1}:root.image;
      const auto padded=Grid::pad(shape[1]);
      const auto& rows=row_output->rows;
      for(int64_t b=band*64;b<std::min(shape[0],(band+1)*64);++b)
        for(int64_t y=0;y<shape[2];++y)for(int64_t x=0;x<shape[3];++x)for(int64_t c=0;c<padded;++c) {
        const auto logical=((b*shape[1]+c)*shape[2]+y)*shape[3]+x;
        values.push_back(c<shape[1]?std::optional<Word>{raw_word(logical)}:std::nullopt);
        if(plan.bias)bias.push_back(c<shape[1]?std::optional<Word>{source_word(2,c)}:std::nullopt);
        // Explicit zero lanes belong to this declared padded row, not to a
        // neighboring logical channel or an inferred parent allocation.
        const auto row=((b*(shape[2]+2)+y)*rows.wp+x);
        targets.push_back(size_t(rows.base+c/rows.row_stride*rows.block_stride+row*rows.row_stride+c%rows.row_stride));
        if(values.size()==8192)flush();
      }
    } else {
      const auto count=plan.direction==Op::WeightGradient?plan.root.parameters():plan.root.outputs;
      const auto per_member=plan.direction==Op::WeightGradient?plan.root.columns.logical_columns():1;
      const auto first=band*128*per_member,last=std::min(count,(band+1)*128*per_member);
      for(int64_t i=first;i<last+(last%2);++i) {
        values.push_back(i<count?std::optional<Word>{raw_word(i)}:std::nullopt);
        targets.push_back(parameter_pack::parameter_word(i));
        if(values.size()==8192)flush();
      }
    }
    flush();
  }
  bool declare_source(Source& source,const row_declarations::Table& table) {
    const auto& read=source.read;
    const auto* tensor=chain_match::tensor_arg(*order.at(node),source.argument);
    if(!tensor || tensor->is_neg() || tensor->is_conj() || !tensor_view_matches(*tensor,read.view))return false;
    std::optional<step_graph::FieldRoot> field;
    if(read.producer) {
      const auto writer=row_declarations::writer_rows(table,*provenance,read);
      if(writer && image_linear::whole_reshape(writer->declaration->view,read.view) &&
          std::holds_alternative<forward_row_values::Identity>(writer->declaration->value.transform)) {
        source.rows=writer->declaration->value.rows;
        source.row_view=writer->declaration->view;
        source.row_source=writer->source;
      } else if(const auto* canonical=table.canonical(*provenance,read)) {
        const auto bytes=adam_layout::layout_product(image_linear::elements(read.view),2);
        if(!image_linear::whole_reshape(canonical->view,read.view) || canonical->bytes!=size_t(bytes) || bytes%4)
          return false;
        source.kind=Source::Canonical;source.bytes=canonical->bytes;
        return true;
      } else if(const auto& request=order.at(*read.producer)->optimizer) {
        // The same captured invocation that selects flat Adam also declares
        // the successor P/M/V layout. Do not reuse the pre-write field root.
        for(const auto& member:request->flat) {
          const std::array<const step_graph::Read*,3> pmv{&member.inputs.parameter,&member.inputs.first_moment,&member.inputs.second_moment};
          for(size_t role=0;role<pmv.size();++role)
            if(auto root=image_linear::written_flat_field(*provenance,read,*read.producer,*pmv[role],role)) {
              if(field)return false;
              field=root;
            }
        }
      }
    } else {
      auto* allocation=xdna_allocation_of(tensor->storage().unsafeGetStorageImpl());
      if(!allocation || read.view.pending || allocation->pending_value.load(std::memory_order_acquire))return false;
      source.boundary_stamp=allocation_stamp(*allocation);
      if(auto ready=capture_row_storage(tensor->storage().unsafeGetStorageImpl());
          ready && image_linear::whole_reshape(ready->view,read.view)) {
        source.rows=describe_row_storage(ready->rows);
        source.row_view=ready->view;
      }
      field=read.view.field_root;
      if(!source.rows && !field) {
        // This read can precede a later write to the same storage. Inspect
        // the boundary allocation without resolving that deferred writer.
        {
          std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
          if(allocation->virtual_value)return false;
        }
        std::lock_guard<std::mutex> lock(allocation->pending_mutex);
        if(allocation->pending_host_write)return false;
        const auto count=image_linear::elements(read.view);
        source.bytes=size_t(adam_layout::layout_product((count-1)/16+1,32));
        return true;
      }
    }
    if(source.rows) {
      if(!source.row_view || source.row_view->sizes.size()!=4)return false;
      source.kind=Source::Rows;source.bytes=source.rows->bytes;
      (void)source.word(image_linear::elements(read.view)-1);
    } else if(field) {
      source.kind=Source::Field;
      if(field->dense_k)return false;  // legacy transport cannot encode Dense P/M/V
      const auto layout=state_field_reads::root_order(*field);
      source.field.emplace(field->values,state_fields::Field(field->field),layout);
      source.view.emplace(field->values,read.view.offset,read.view.sizes,read.view.strides);
      source.bytes=source.field->bytes();
    } else return false;
    return true;
  }
  void rebind_row_versions() override {
    for (auto& source:sources) if (source.boundary_stamp) {
      *source.boundary_stamp=unbound_row_stamp();
      if (const auto* tensor=chain_match::tensor_arg(*order.at(node),source.argument))
        if (auto* allocation=xdna_allocation_of(tensor->storage().unsafeGetStorageImpl()))
          *source.boundary_stamp=allocation_stamp(*allocation);
    }
  }
  RowRecipe snapshot_row_recipe() override {
    for (auto& source:sources) if (source.boundary_stamp) *source.boundary_stamp=unbound_row_stamp();
    return row_recipe(*this,&Exec::sources,&Exec::buffers,&Exec::actions,&Exec::recipes,
        &Exec::destination,&Exec::controls,&Exec::frames,&Exec::packed,&Exec::packed_bias,&Exec::weight_q,&Exec::bias_ones);
  }
  void plan_row_handoffs(const row_declarations::Table& table)override {
    for(size_t i=0;i<sources.size();++i) {
      if(!declare_source(sources[i],table)) {skip("image Linear has no checked physical source at its read event");return;}
      buffers[i].bytes=sources[i].bytes;
    }
    compile_geometry();
  }
  bool sources_ready() const override {
    for(const auto& source:sources)
      if(producer_fell_back(source.read)) return skip("image Linear source producer fell back");
    return true;
  }
  bool prepare_data() {
    TORCH_CHECK(!actions.empty(),"selected image Linear lost its declared source formats");
    for(size_t i=0;i<sources.size();++i) {
      const auto& source=sources[i];const auto* tensor=chain_match::tensor_arg(*order.at(node),source.argument);
      TORCH_CHECK(tensor && !tensor->is_neg() && !tensor->is_conj() && tensor->scalar_type()==at::kBFloat16 &&
          tensor_view_matches(*tensor,source.read.view),"image Linear source view changed before private preparation");
      auto* allocation=allocation_from_tensor(*tensor);
      TORCH_CHECK(!source.read.producer || order.at(*source.read.producer)->done,
          "image Linear source was not completed at its declared event");
      TORCH_CHECK(!source.boundary_stamp || allocation_matches(source.boundary_stamp,*allocation),
          "image Linear boundary input changed after declaration");
      const auto version=allocation_stamp(*allocation);versions.emplace_back(*tensor,version);
      if(source.kind==Source::Rows) {
        std::optional<PublishedRowSource> current;
        if(source.row_source && saved_sources) {
          if(const auto* saved=saved_sources->find(*source.row_source))
            if(const auto* rows=std::get_if<PublishedRowSource>(saved))current=*rows;
        } else current=capture_row_storage(tensor->storage().unsafeGetStorageImpl());
        const auto actual=current?describe_row_storage(current->rows):std::nullopt;
        TORCH_CHECK(current && actual && row_copy::same(*actual,*source.rows) &&
            row_declarations::same_view(current->view,*source.row_view) && published_rows_current(*tensor,*current),
            "image Linear source lost its stamped published rows");
        rows_keep.push_back(*current);
        buffers[i].owner=std::shared_ptr<Conv3x3wPacked>(current->rows.buffer,current->rows.npu);
      } else if(source.kind==Source::Field) {
        auto field=adam_engine::state_field_owner(*tensor);
        const bool same_order=field && state_fields::same_order(field->order,source.field->order);
        TORCH_CHECK(field && field->values==source.field->values && field->field==source.field->field && same_order,
            "image Linear source lost its completed logical BF16 field");
        // The P/M/V field is the Adam kernel's BF16 store, not its
        // accumulator or the packed coefficient representation.
        fields.push_back(field);buffers[i].owner=field->state;
        buffers[i].base=uint64_t(field->first)*adam_layout::kInObj*2;
      } else if(source.kind==Source::Canonical) {
        TORCH_CHECK(allocation->bo && tensor->storage().nbytes()==source.bytes && allocation->bytes>=source.bytes &&
            allocation->coherency==XdnaCoherency::DeviceDirty && !allocation->pending_value.load(std::memory_order_acquire),
            "image Linear canonical producer did not publish a complete device BO");
        {std::lock_guard<std::mutex> lock(allocation->pending_mutex);
          TORCH_CHECK(!allocation->pending_host_write,"image Linear canonical producer has pending host work");}
        {std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
          TORCH_CHECK(!allocation->virtual_value,"image Linear canonical producer published a different layout");}
        buffers[i].canonical=allocation->bo;
      } else {
        TORCH_CHECK(!source.read.producer && !source.read.view.pending && !allocation->pending_value.load(),
            "image Linear cannot upload an internal value");
        {std::lock_guard<std::mutex> lock(allocation->pending_mutex);TORCH_CHECK(!allocation->pending_host_write,"image Linear external upload became a deferred value");}
        TORCH_CHECK(!virtual_value_of(*tensor),"image Linear external upload became a virtual value");
      }
    }
    for(size_t i=0;i<sources.size();++i) {
      auto& buffer=buffers[i];
      if(sources[i].kind==Source::External) {
        const auto& tensor=versions[i].first;
        buffer.owner=tiled_pool_exec::Exec::zeros(buffer.bytes);
        std::memcpy(buffer.owner->ptr,cpu_alias_unchecked(tensor).data_ptr(),size_t(tensor.numel())*2);sync(buffer.owner);
      } else if(sources[i].kind!=Source::Canonical) {
        TORCH_CHECK(buffer.owner && buffer.base<=buffer.owner->bytes && buffer.bytes<=buffer.owner->bytes-buffer.base,
            "image Linear live source is shorter than its declared root");
        flush_for_npu_read(*buffer.owner,"image Linear declared source");
      }
    }
    for(size_t i=sources.size();i<buffers.size();++i) {
      auto& buffer=buffers[i];buffer.owner=tiled_pool_exec::Exec::zeros(buffer.bytes);
      if(!buffer.controls.empty()) {
        std::memcpy(buffer.owner->ptr,buffer.controls.data(),buffer.controls.size()*2);sync(buffer.owner);
        std::vector<uint16_t>().swap(buffer.controls);
      } else if(bias_ones==i) {
        // dbias is a dot with the reduction's unit raster. This constant
        // operand depends only on geometry, not a source value or a control.
        auto* units=static_cast<uint16_t*>(buffer.owner->ptr);
        for(int64_t r=0;r<plan.reduction.values;++r)units[plan.reduction.physical(r)*64]=0x3f80;
        sync(buffer.owner);
      }
    }
    return true;
  }
  void lower(){
    stream.reserve(actions.size());
    for(const auto& action:actions)stream.push_back(recipes.at(action.recipe));
  }
  bool load_programs(){return load_selected_stream(0);}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind() {
    for(const auto& action:actions) {
      chain_exec::Targets bound;
      for(const auto& [argument,refs]:action.bindings)for(const auto& ref:refs) {
        const auto& buffer=buffers.at(ref.buffer);
        TORCH_CHECK(ref.offset<buffer.bytes && (buffer.canonical ||
            (buffer.owner && buffer.base<=buffer.owner->bytes && buffer.bytes<=buffer.owner->bytes-buffer.base)),
            "image Linear source window no longer belongs to its owner");
        bound[argument].push_back({buffer.canonical?buffer.canonical:buffer.owner->bo,buffer.base+ref.offset});
      }
      targets.push_back(std::move(bound));
    }
    return true;
  }
  void results() {
    for(const auto& [tensor,version]:versions)TORCH_CHECK(allocation_matches(version,*allocation_from_tensor(tensor)) &&
        !tensor.is_neg() && !tensor.is_conj(),"image Linear source changed before final publication");
    at::Tensor output;
    if(row_output) {
      const auto channels=plan.direction==Op::Forward?plan.root.outputs:plan.root.image[1];
      output=grid->rows_tensor(buffers[destination].owner,channels,0,true,false);
      virtual_value_of(output)->rows->zero_channels=true;
    } else {
      const auto& meta=order.at(node)->out_meta.at(0);
      output=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),at::kBFloat16);
      const adam_engine::StateFieldValue field{buffers[destination].owner,0,output.numel(),allocation_stamp(*allocation_from_tensor(output)),
          adam_engine::StateField::Parameter,adam_engine::FlatStateOrder{}};
      adam_engine::finish_state_root(output,field);
    }
    std::vector<at::Tensor> values;values.push_back(std::move(output));finish_node(*order.at(node),std::move(values));
  }
  bool run()override {
    execution_pipeline::CostScope cost_scope(contract.prepare_label);
    TORCH_CHECK(read_event && *read_event==node,"image Linear ran outside its original event");
    // The selected recipes use geometry only. Finish cold compilation before
    // pinning private control, operand and destination buffers at this event.
    const auto phase=[&](const char* what) {  // debug memory/progress receipt
      if(!std::getenv("XDNA_LAZY_GRAPH_DEBUG"))return;
      const auto rss=execution_pipeline::parent_rss();
      std::fprintf(stderr,"torch-xdna2: image Linear #%lu %s actions=%zu RssAnon=%lld kB\n",
          (unsigned long)order.at(node)->seq,what,actions.size(),rss.anon_kb);
    };
    lower();
    phase("enter load_programs");
    if (!load_programs()) return false;
    phase("before prepare_data");
    if (!prepare_data() || !host_objects() || !bind()) return false;
    phase("before dispatch");
    dispatch();
    phase("after dispatch");
    results();
    return true;
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const image_linear::Plan& plan,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,plan,order,std::move(flow));
}
} // namespace image_linear_exec
