# Supported models and quantizations, in detail

The short table is in the [README](../../README.md#supported-and-optimized). This page says what was tuned for each file.

| Model | Quantization | 1 GPU | 2 GPUs (tensor parallel) | Context | Status |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | **UD-Q4_K_M** | optimized | optimized | 1K - 1M | [details](QWEN4.md) |
| Qwen4-35B-A3B | **UD-Q8_K_XL** | BF16 projections exact, small-window BF16 kernel | same, BF16 tensor-parallel slices | 1K - 1M | new 12-14; closest to BF16 (first-token KL median 0.037 vs Q8_0 0.054) |
| Qwen4-35B-A3B | **UD-Q6_K_XL** | Q6_K experts on the fused prefill kernels | same | 1K - 1M | new 12-15; 30 GB, KLD vs BF16 0.032 / 0.022 (wiki / code), about Q8_0 (0.030 / 0.021) |
| Qwen4-35B-A3B | **UD-IQ4_XS** | fused FP16 prefill experts (incl. its Q4_K downs) | same + tensor-parallel prompt path | 1K - 1M | new 12-19; prefill 8K 6.8K tok/s (1 GPU), 11.4K (2 GPUs); decode 365 tok/s (1 GPU), 528 (2 GPUs) |
| Qwen4-35B-A3B | **UD-IQ3_XXS** | fused FP16 prefill experts (IQ3 / IQ4 / Q4_K mix) | same + tensor-parallel prompt path | 1K - 1M | new 12-19; prefill 8K 6.5K (1 GPU), 11.2K (2 GPUs); decode 323 (1 GPU), 430 (2 GPUs) |
| Qwen4-35B-A3B | Q8_0 | decode + prefill experts tuned | decode + prefill experts tuned | 1K - 1M | [details](QWEN4.md#q8_0) |
| **Qwen3.8-Flash-Next** | **IQ3_S** | optimized | optimized | 1K - 256K (the model's limit) | [details](FLASH_NEXT.md) |
| Qwen3.8-Flash-Next | **UD-IQ4_XS** | optimized | optimized | 1K - 256K (the model's limit) | [details](FLASH_NEXT.md) |
| Qwen3.8-Flash-Next | **UD-Q4_K_XL** | optimized | optimized | 1K - 256K (the model's limit) | [details](FLASH_NEXT.md) |

**Several requests at once** is tuned for two cards with Qwen4-35B-A3B UD-Q4_K_M and UD-IQ4_XS: up to 16 requests, up to 256K tokens each ([how to run it](QWEN4.md#several-requests-at-once)). It is not tuned yet for the other files; there, use one request at a time.

Other upstream models and quantizations still run, but with upstream's untuned kernels.
