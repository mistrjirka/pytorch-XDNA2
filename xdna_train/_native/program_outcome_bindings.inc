// Included inside PYBIND11_MODULE. Native graph loading uses the same decoder,
// without acquiring the GIL or consulting Python compiler objects.
m.def("read_program_outcome", [](const std::string& path, const std::string& source,
                                  const std::string& request_id, const std::string& request) {
  namespace py = pybind11;
  auto outcome = program_outcome::read(path, source, request_id, request);
  py::dict result;
  if (!outcome) {
    result["status"] = "unbuilt";
  } else if (auto* image = std::get_if<program_outcome::Image>(&outcome->result)) {
    result["status"] = "verified";
    result["static_identity"] = image->static_identity;
    result["stack_budget"] = image->stack_budget;
  } else {
    const auto& conflict = std::get<program_partition::Rejected>(outcome->result);
    result["status"] = "conflict";
    switch (conflict.resource) {
      case program_partition::Resource::Code: result["resource"] = "code"; break;
      case program_partition::Resource::CoreData: result["resource"] = "core_data"; break;
      case program_partition::Resource::MemoryTileData: result["resource"] = "memory_tile_data"; break;
    }
    result["required"] = conflict.required;
    result["capacity"] = conflict.capacity;
  }
  return result;
}, "Read bounded source/request-bound compiler outcomes through the native loader");
