// include/strata/nemochonk/ffn.hpp - reference quantized linear + squared-ReLU FFN blocks.
#pragma once

#include "strata/nemochonk/forward.hpp"

#include <vector>

namespace strata::nemochonk {

// y = W x, where W is any supported quantized tensor with row width == x.size().
inline void linear(const TensorView& W, const std::vector<float>& x, std::vector<float>& y) {
    if (W.row_elements() != x.size()) throw std::invalid_argument("linear: input width != tensor row width");
    y.resize((size_t)W.rows());
    matvec(W, x.data(), y.data(), W.rows());
}

// out = Down(relu_sqr(Up(x))). Shared by dense trunk FFN and the shared MoE expert.
inline void dense_ffn(const TensorView& up, const TensorView& down, const std::vector<float>& x,
                      std::vector<float>& out, std::vector<float>& hidden) {
    linear(up, x, hidden);
    for (float& v : hidden) v = relu_sqr(v);
    linear(down, hidden, out);
}

// Final logits: y = output_head @ normalized_hidden.
inline void output_logits(const PrefixWeights& w, const std::vector<float>& normalized,
                          std::vector<float>& logits) {
    linear(w.output, normalized, logits);
}

} // namespace strata::nemochonk
