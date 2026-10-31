// Included inside PYBIND11_MODULE. This pure entry point lets the planner
// validate compiler feedback before the executor starts using mixed images.
m.def("choose_programs", [](const pybind11::list& stage_data, const pybind11::list& candidate_data) {
  namespace py = pybind11;
  namespace pp = program_partition;
  auto fields = [](const py::dict& d, std::initializer_list<const char*> keys) {
    TORCH_CHECK(d.size() == keys.size(), "XDNA program partition: unexpected fields");
    for (auto key : keys) TORCH_CHECK(d.contains(key), "XDNA program partition: missing ", key);
  };
  auto names = [](const py::handle& value) {
    TORCH_CHECK(py::isinstance<py::list>(value), "XDNA program partition: capabilities must be a list");
    std::set<std::string> result;
    for (auto item : value.cast<py::list>()) {
      TORCH_CHECK(py::isinstance<py::str>(item), "XDNA program partition: capability must be a name");
      auto name = item.cast<std::string>();
      TORCH_CHECK(!name.empty() && result.insert(name).second, "XDNA program partition: duplicate or empty capability");
    }
    return result;
  };
  auto integer = [](const py::handle& value) {
    TORCH_CHECK(py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value),
                "XDNA program partition: byte counts must be integers");
    return value.cast<int64_t>();
  };
  auto resource = [](const std::string& value) {
    if (value == "code") return pp::Resource::Code;
    if (value == "core_data") return pp::Resource::CoreData;
    TORCH_CHECK(value == "memory_tile_data", "XDNA program partition: unknown resource ", value);
    return pp::Resource::MemoryTileData;
  };
  auto resource_name = [](pp::Resource value) {
    switch (value) {
      case pp::Resource::Code: return "code";
      case pp::Resource::CoreData: return "core_data";
      case pp::Resource::MemoryTileData: return "memory_tile_data";
    }
    TORCH_CHECK(false, "XDNA program partition: invalid resource");
  };
  std::vector<pp::Stage> stages;
  for (const auto& value : stage_data) {
    auto d = value.cast<py::dict>();
    fields(d, {"profile", "capabilities", "cut_before"});
    TORCH_CHECK(py::isinstance<py::bool_>(d["cut_before"]), "XDNA program partition: cut_before must be boolean");
    stages.push_back({{d["profile"].cast<std::string>(), names(d["capabilities"])}, d["cut_before"].cast<bool>()});
  }
  std::vector<pp::Candidate> candidates;
  for (const auto& value : candidate_data) {
    auto d = value.cast<py::dict>();
    fields(d, {"identity", "profile", "capabilities", "outcome"});
    pp::Candidate c{d["identity"].cast<std::string>(), {d["profile"].cast<std::string>(), names(d["capabilities"])}, pp::Unbuilt{}};
    auto outcome = d["outcome"].cast<py::dict>();
    TORCH_CHECK(outcome.contains("status"), "XDNA program partition: outcome needs status");
    auto status = outcome["status"].cast<std::string>();
    if (status == "unbuilt" || status == "verified") {
      fields(outcome, {"status"});
      if (status == "verified") c.outcome = pp::Verified{};
    } else {
      TORCH_CHECK(status == "conflict", "XDNA program partition: unknown outcome ", status);
      fields(outcome, {"status", "resource", "required", "capacity"});
      c.outcome = pp::Rejected{resource(outcome["resource"].cast<std::string>()), integer(outcome["required"]), integer(outcome["capacity"])};
    }
    candidates.push_back(std::move(c));
  }
  auto result = pp::choose_programs(stages, candidates);
  py::dict out;
  if (auto* ready = std::get_if<pp::Ready>(&result)) {
    out["status"] = "ready";
    std::vector<std::string> programs;
    for (auto i : ready->programs) programs.push_back(candidates[i].identity);
    out["programs"] = programs;
    py::list boundaries;
    for (size_t i = 0; i < ready->switches.size(); ++i) {
      py::dict boundary;
      const auto& proof = ready->conflicts[i];
      boundary["stage"] = ready->switches[i];
      boundary["resource"] = resource_name(proof.resource);
      boundary["required"] = proof.required;
      boundary["capacity"] = proof.capacity;
      boundaries.append(boundary);
    }
    out["boundaries"] = boundaries;
  } else if (auto* pending = std::get_if<pp::NeedsBuild>(&result)) {
    out["status"] = "needs_build";
    std::vector<std::string> programs;
    for (auto i : pending->programs) programs.push_back(candidates[i].identity);
    out["programs"] = programs;
  } else if (auto* missing = std::get_if<pp::NeedsComposition>(&result)) {
    out["status"] = "needs_composition";
    py::list pairs;
    for (const auto& [left, right] : missing->programs)
      pairs.append(py::make_tuple(candidates[left].identity, candidates[right].identity));
    out["programs"] = pairs;
  } else {
    out["status"] = "infeasible";
  }
  return out;
}, "Choose programs for a complete cyclic stage schedule from verified compiler outcomes");
