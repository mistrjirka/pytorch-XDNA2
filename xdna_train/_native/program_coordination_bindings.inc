// Included inside PYBIND11_MODULE. The graph executor can call coordinate()
// directly with its typed descriptors. This binding is only the test boundary.
m.def("coordinate_program_streams", [](const pybind11::list& values, const std::string& root,
                                        const std::string& source, const pybind11::object& cut_data) {
  namespace py = pybind11;
  namespace pc = program_coordination;
  namespace pp = program_partition;
  const auto catalogue = program_stream::catalogue();
  program_stream::StreamList streams;
  for (const auto& item : values) {
    const auto data = item.cast<py::dict>();
    TORCH_CHECK(data.size() == 4 && data.contains("family") && data.contains("key") && data.contains("arguments") &&
                    data.contains("selectors"), "XDNA program coordination: expected a typed stream descriptor");
    program_stream::Stream stream{data["family"].cast<std::string>(), data["key"].cast<std::string>(),
                                  data["arguments"].cast<std::string>(), {}};
    const auto fields = data["selectors"].cast<py::dict>();
    const auto found = catalogue.engine_of.find(stream.family);
    if (found != catalogue.engine_of.end() && found->second == "window") {
      TORCH_CHECK(fields.size() == program_stream::kWindowFields.size(), "XDNA program coordination: missing window selector");
      program_stream::WindowSelectors selectors;
      for (size_t i = 0; i < program_stream::kWindowFields.size(); ++i) {
        const auto name = program_stream::kWindowFields[i];
        TORCH_CHECK(fields.contains(name), "XDNA program coordination: missing ", name);
        const auto value = fields[name];
        TORCH_CHECK(py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value),
                    "XDNA program coordination: selectors must be integers");
        selectors[i] = value.cast<int64_t>();
      }
      stream.selectors = selectors;
    } else {
      TORCH_CHECK(fields.size() == 0, "XDNA program coordination: foreign stream selectors");
    }
    streams.push_back(std::move(stream));
  }
  std::vector<bool> cuts;
  if (!cut_data.is_none()) {
    TORCH_CHECK(py::isinstance<py::list>(cut_data), "XDNA program coordination: cuts must be a list");
    for (const auto& value : cut_data.cast<py::list>()) {
      TORCH_CHECK(py::isinstance<py::bool_>(value), "XDNA program coordination: cuts must be boolean");
      cuts.push_back(value.cast<bool>());
    }
    TORCH_CHECK(cuts.size() == streams.size(), "XDNA program coordination: cut count differs from streams");
  }
  pc::Plan plan;
  {
    py::gil_scoped_release release;
    plan = pc::coordinate(streams, catalogue, root, source, cuts);
  }
  py::dict result;
  py::list programs, boundaries, builds, images;
  auto program_ids = [&](const auto& ids) {
    for (auto index : ids) programs.append(plan.choice.candidates[index].identity);
  };
  if (auto* ready = std::get_if<pp::Ready>(&plan.choice.result)) {
    result["status"] = "ready";
    program_ids(ready->programs);
    for (size_t i = 0; i < ready->switches.size(); ++i) {
      py::dict boundary;
      const auto& conflict = ready->conflicts[i];
      boundary["stage"] = ready->switches[i];
      boundary["resource"] = pp::resource_name(conflict.resource);
      boundary["required"] = conflict.required;
      boundary["capacity"] = conflict.capacity;
      boundaries.append(boundary);
    }
    std::set<std::string> selected;
    for (auto index : ready->programs) selected.insert(plan.choice.candidates[index].identity);
    for (const auto& request : selected) {
      const auto& cached = plan.cached.at(request);
      const auto& image = std::get<program_outcome::Image>(cached.outcome.result);
      py::dict entry;
      entry["request"] = request;
      entry["directory"] = cached.directory.string();
      entry["source_identity"] = cached.outcome.source_identity;
      entry["request_identity"] = cached.outcome.request_identity;
      entry["static_identity"] = image.static_identity;
      images.append(entry);
    }
  } else if (auto* pending = std::get_if<pp::NeedsBuild>(&plan.choice.result)) {
    result["status"] = "needs_build";
    program_ids(pending->programs);
  } else if (auto* missing = std::get_if<pp::NeedsComposition>(&plan.choice.result)) {
    result["status"] = "needs_composition";
    for (const auto& [left, right] : missing->programs)
      programs.append(py::make_tuple(plan.choice.candidates[left].identity, plan.choice.candidates[right].identity));
  } else {
    result["status"] = "infeasible";
  }
  for (const auto& build : plan.builds) {
    py::dict job;
    job["request"] = build.request;
    job["seed"] = build.seed;
    job["family"] = streams.at(build.seed).family;
    job["arguments"] = streams.at(build.seed).arguments;
    builds.append(job);
  }
  result["programs"] = programs;
  result["boundaries"] = boundaries;
  result["builds"] = builds;
  result["images"] = images;
  return result;
}, pybind11::arg("streams"), pybind11::arg("cache"), pybind11::arg("source"), pybind11::arg("cuts") = pybind11::none());
