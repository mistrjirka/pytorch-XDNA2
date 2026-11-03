#pragma once

#include "program_coordination.h"
#include "program_kernel.h"

#include <string>

namespace program_selection {
// One image of a structure's whole-step choice. Chains, dW jobs and optimizer
// steps all hold this, so a stream never picks an image on its own.
struct Program {
  std::string canonical;
  program_coordination::Cached image;
  program_kernel::Identity identity;
};
}  // namespace program_selection
