// src/core/build_info.cpp - the commit and the options of this build, for --debug (strata/core/debug_report.hpp).
// The header is written at every build (cmake/strata_build_info.cmake); a build made another way has none.
#if __has_include("strata_build_info.h")
#include "strata_build_info.h"
#endif
#if !defined(STRATA_BUILD_COMMIT)
#define STRATA_BUILD_COMMIT "unknown"
#define STRATA_BUILD_OPTIONS "unknown"
#endif

namespace strata::core::debug {
const char* build_commit() { return STRATA_BUILD_COMMIT; }
const char* build_options() { return STRATA_BUILD_OPTIONS; }
}  // namespace strata::core::debug
