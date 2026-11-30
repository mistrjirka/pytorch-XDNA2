#pragma once

namespace program_bindings {
inline program_stream::StreamList streams(const pybind11::list& values, const program_stream::Catalogue& catalogue) {
  namespace py = pybind11;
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
  return streams;
}

inline std::vector<program_partition::Requirement> requirements(const pybind11::list& values,
                                                               const program_stream::Catalogue& catalogue) {
  namespace py = pybind11;
  std::vector<program_partition::Requirement> result;
  for (const auto& item : values) {
    const auto data = item.cast<py::dict>();
    TORCH_CHECK(data.size() == 2 && data.contains("profile") && data.contains("capabilities"),
                "XDNA program images: expected profile and capabilities");
    TORCH_CHECK(py::isinstance<py::str>(data["profile"]) && py::isinstance<py::list>(data["capabilities"]),
                "XDNA program images: expected a profile name and capability list");
    program_partition::Requirement required{data["profile"].cast<std::string>(), {}};
    for (const auto& value : data["capabilities"].cast<py::list>()) {
      TORCH_CHECK(py::isinstance<py::str>(value), "XDNA program images: capability must be a name");
      const auto name = value.cast<std::string>();
      TORCH_CHECK(!name.empty() && required.capabilities.insert(name).second, "XDNA program images: duplicate or empty capability");
    }
    catalogue.request_json(required);
    result.push_back(std::move(required));
  }
  return result;
}

inline std::vector<bool> cuts(const pybind11::object& cut_data, size_t count) {
  namespace py = pybind11;
  std::vector<bool> cuts;
  if (!cut_data.is_none()) {
    TORCH_CHECK(py::isinstance<py::list>(cut_data), "XDNA program coordination: cuts must be a list");
    for (const auto& value : cut_data.cast<py::list>()) {
      TORCH_CHECK(py::isinstance<py::bool_>(value), "XDNA program coordination: cuts must be boolean");
      cuts.push_back(value.cast<bool>());
    }
    TORCH_CHECK(cuts.size() == count, "XDNA program coordination: cut count differs from streams");
  }
  return cuts;
}

inline pybind11::dict describe(const program_coordination::Plan& plan, const program_stream::StreamList* streams = nullptr) {
  namespace py = pybind11;
  namespace pp = program_partition;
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
    if (streams) {
      job["seed"] = build.seed;
      job["family"] = streams->at(build.seed).family;
      job["arguments"] = streams->at(build.seed).compiler_arguments();
    } else {
      job["stage"] = build.seed;
    }
    builds.append(job);
  }
  result["programs"] = programs;
  result["boundaries"] = boundaries;
  result["builds"] = builds;
  result["images"] = images;
  return result;
}
inline pybind11::dict describe(const program_coordination::Plan& plan, const program_stream::StreamList& streams) {
  return describe(plan, &streams);
}
}  // namespace program_bindings
