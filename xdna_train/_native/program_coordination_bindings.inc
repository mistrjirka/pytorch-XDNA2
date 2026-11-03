// The production graph uses typed descriptors directly, without this DTO boundary.
m.def("coordinate_program_streams", [](const pybind11::list& values, const std::string& root,
                                        const std::string& source, const pybind11::object& cut_data) {
  const auto catalogue = program_stream::catalogue();
  auto streams = program_bindings::streams(values, catalogue);
  auto cuts = program_bindings::cuts(cut_data, streams.size());
  program_coordination::Plan plan;
  {
    pybind11::gil_scoped_release release;
    plan = program_coordination::coordinate(streams, catalogue, root, source, cuts);
  }
  return program_bindings::describe(plan, streams);
}, pybind11::arg("streams"), pybind11::arg("cache"), pybind11::arg("source"), pybind11::arg("cuts") = pybind11::none());

m.def("compile_program_streams", [](const pybind11::list& values, const pybind11::object& cut_data) {
  const auto catalogue = program_stream::catalogue();
  auto streams = program_bindings::streams(values, catalogue);
  auto cuts = program_bindings::cuts(cut_data, streams.size());
  program_coordination::Plan plan;
  {
    pybind11::gil_scoped_release release;
    auto service = program_compiler_service();
    TORCH_CHECK(service, "XDNA program compiler is not configured");
    plan = service->prepare(streams, catalogue, cuts);
  }
  return program_bindings::describe(plan, streams);
}, pybind11::arg("streams"), pybind11::arg("cuts") = pybind11::none());

m.def("compile_program_images", [](const pybind11::list& values, const pybind11::object& cut_data) {
  const auto catalogue = program_stream::catalogue();
  auto requirements = program_bindings::requirements(values, catalogue);
  auto cuts = program_bindings::cuts(cut_data, requirements.size());
  program_coordination::Plan plan;
  {
    pybind11::gil_scoped_release release;
    auto service = program_compiler_service();
    TORCH_CHECK(service, "XDNA program compiler is not configured");
    plan = service->prepare_images(requirements, catalogue, cuts);
  }
  return program_bindings::describe(plan);
}, pybind11::arg("requirements"), pybind11::arg("cuts") = pybind11::none());

m.def("configure_program_compiler", [](const std::string& root, const std::string& source,
                                       const std::vector<std::string>& command) {
  auto service = std::make_shared<program_build::Service>(program_build::Compiler{root, source, command},
      size_t(iron_build_report().max_jobs()), [](const program_build::Job& job) {
        auto& budget = iron_build_report();
        budget.acquire_slot();
        struct Slot {
          IronBuildReport& budget;
          ~Slot() { budget.release_slot(); }
        } slot{budget};
        return program_build::compile(job);
      }, program_build::Observer{[] { iron_build_report().add(); },
                                [](program_build::Completion result) { iron_build_report().finish(result); }});
  // Destroy the former service outside the GIL. Existing callers retain it.
  std::shared_ptr<program_build::Service> previous;
  {
    std::lock_guard<std::mutex> lock(program_compiler_mutex());
    previous = std::exchange(program_compiler_slot(), std::move(service));
  }
  pybind11::gil_scoped_release release;
  previous.reset();
}, pybind11::arg("cache"), pybind11::arg("source"), pybind11::arg("command"));
