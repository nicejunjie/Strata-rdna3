// include/strata/nemochonk/hip_backend.hpp - public control for the optional HIP matvec backend.
#pragma once
#include <string>

namespace strata::nemochonk {
// Returns true when HIP is compiled in, the device is usable and the accelerator hook is installed.
bool enable_hip_matvec(std::string& err);
} // namespace strata::nemochonk
