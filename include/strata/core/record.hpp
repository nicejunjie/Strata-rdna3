// record.hpp - the body of a graph capture.  Between begin and end a kernel wrapper may throw (kernels/launch_fail.hpp): the capture must be
// ended all the same, or its stream stays in it and every later launch on it is recorded instead of run.  So whatever is recorded runs in
// here, a throw is the same `false` with a message as a refusal the code saw itself, and there is one way out of a capture.
#pragma once
#include <exception>
#include <string>

namespace strata::core {
template <class F> bool recorded(const char* who, std::string& err, F&& body) {
    try {
        return body();
    } catch (const std::exception& e) {
        err = std::string(who) + ": " + e.what();
        return false;
    }
}
}  // namespace strata::core
