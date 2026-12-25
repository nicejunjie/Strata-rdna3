// launch_fail.hpp - what a kernel wrapper does when its launch (or an argument of it) is refused.  Selected-geometry builds: it throws, so a
// batch window that could not be recorded costs one stream (core/batch_fail.hpp) and not the process with all of them; where nobody
// catches it the process ends with the message, as before.  Every other build: the message and exit(1), as before.
#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
[[noreturn]]
#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
inline void launch_failed(const char* fmt, ...) {
    char b[512];
    va_list a;
    va_start(a, fmt);
    std::vsnprintf(b, sizeof b, fmt, a);
    va_end(a);
#if __has_include("strata/core/geometry_selected.hpp")
    std::string s(b);
    while (!s.empty() && s.back() == '\n') s.pop_back();
    throw std::runtime_error(s);
#else
    std::fputs(b, stderr);
    std::exit(1);
#endif
}
}  // namespace strata::kernels
