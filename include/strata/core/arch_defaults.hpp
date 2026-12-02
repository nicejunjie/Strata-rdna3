// include/strata/core/arch_defaults.hpp - the per-architecture defaults of switches that are exact everywhere.
//
// Every gfx1151 (Strix Halo, RDNA3.5, unified memory) switch in the table was measured on Aurora (experiments/s23 .. s26,
// the c-best3-v4.2 config) with BYTE-IDENTICAL output against the same engine with the switch off: the same token ids at
// 4K / 32K / 64K and on four models, and a bitwise harness per kernel.  They are therefore on by default on that
// architecture and nowhere else: a CUDA build and every other HIP architecture run the code they always ran.
// Switches that change bits (STRATA_PF_GEMM, STRATA_PF_FUSED, STRATA_HC_UPMIX, STRATA_PA_FAST, STRATA_HIP_WMMA,
// STRATA_SELECT_WMMA, STRATA_HC_Q8: rounding-level, KL-gated) stay opt-in in THIS table; docs/STRIX_HALO.md lists them.  Five of them
// (HIP_WMMA, PF_GEMM, PA_FAST, SELECT_WMMA, HC_UPMIX) are an opt-in set on an integrated Radeon (igpu_default_env() below).
//
// A switch the user set (to anything) is never overridden; STRATA_GFX1151_DEFAULTS=0 turns the whole table off.
#pragma once

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// The environment settings that are the defaults of `gcn_arch` (hipDeviceProp_t::gcnArchName; "gfx1151" or
/// "gfx1151:sramecc-:xnack-"): empty for every other architecture.
std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch);

/// The integrated Radeons (Phoenix / Hawk Point 780M gfx1103, Strix Point 890M / 880M gfx1150, Strix Halo gfx1151) whose
/// matrix-core prompt set is offered (opt-in; 021-minipc).  Pure architecture-name test; the caller adds the UMA test.
bool igpu_prompt_defaults_arch(const char* gcn_arch);

/// 021-minipc: the matrix-core prompt set changes bits.  The owner approved it as the DEFAULT of the Radeon 780M only (gfx1103,
/// integrated, Linux): prompts 1.60x (1K) / 2.03x (4K), decode within 0.1%, greedy ids identical in 6 of 6 pairs (notes-021-minipc.md).
/// gfx1150 / gfx1151 (no hardware) and Windows keep it off by default.  STRATA_IGPU_PROMPT_SET=1 turns it on for any integrated
/// arch of igpu_prompt_defaults_arch, STRATA_IGPU_PROMPT_SET=0 (or STRATA_IGPU_DEFAULTS=0) turns it off.
inline constexpr bool kIgpuPromptSetDefaultOn = true;
bool igpu_prompt_set_enabled(const char* gcn_arch, bool windows);

/// 021-minipc: UMA mode (the expert arena stays unregistered).  Exact (no bit changes) but NOT a default: measured on the 780M it was
/// 1-4% slower and did not stop the resets (4 of 20 runs against 1 of 10), so kIgpuUmaArenaDefaultOn is false.  When true it applies
/// to the Radeon 780M only (gfx1103, integrated, Linux).  EXCEPT a Strix Halo on Windows (gfx1151, integrated): there it is always on (0.2.1.2,
/// registering the arena used up all free VRAM and the engine did not start).  STRATA_UMA_REGISTER=1
/// registers the arena as before; STRATA_ARENA_PIN_GIB=none selects UMA mode per run.
inline constexpr bool kIgpuUmaArenaDefaultOn = false;
bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on = kIgpuUmaArenaDefaultOn);

/// The matrix-core prompt set an integrated GPU takes when `igpu_prompt_set_enabled()`: STRATA_HIP_WMMA, STRATA_PF_GEMM, STRATA_PA_FAST,
/// STRATA_SELECT_WMMA, STRATA_HC_UPMIX, all "1".  Empty unless `integrated` (hipDeviceProp_t::integrated: the device
/// shares the host's memory) AND the architecture is one of `igpu_prompt_defaults_arch`: a discrete card of the same
/// architecture family (RX 7900 XTX gfx1100, R9700 gfx1201, ...) and every CUDA / SYCL build get nothing.  These change
/// bits (KL-gated, notes-153-igpu.md); every switch keeps =0 as its off switch and STRATA_IGPU_DEFAULTS=0 turns the set off.
std::vector<std::pair<std::string, std::string>> igpu_default_env(const char* gcn_arch, bool integrated);

/// Sets `arch_default_env(gcn_arch)` and, when `integrated`, `igpu_default_env(gcn_arch, true)` in this process's
/// environment where the user has not set the variable, prints one line to stderr per table when it set anything, and
/// returns the names it set.  `integrated` is true when every visible GPU is an integrated one.  Call once, before any
/// engine code reads its switches (they are read lazily, at first use).
std::vector<std::pair<std::string, std::string>> gfx1100_default_env(const char* gcn_arch, int n_devices, bool tensor_parallel);

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated = false, int n_devices = 0, bool tensor_parallel = false);

// [claude] mmqrule-20261201 (results/derive-20261129/cpuitems/rule-MMQ.md sec. 7, R-MMQ frozen): the prompt MMQ tile cap
// (STRATA_PREFILL_MMQ_TILE_ROWS) as an engine default.  Policy: an engine constant (D7: flat optimum over 16..64 on IQ3), not
// derived from a pack fact; only WHERE it applies comes from facts (the TP pair and an IQ-type expert layer in the pack).

/// The gfx1100 table's tier B gates (gfx1100_default_env's TP pair): discrete gfx1100 (`gcn_arch` nullptr for an integrated
/// card), `tensor_parallel` with at least two cards, STRATA_GFX1100_DEFAULTS not 0.  Reads the environment.
bool gfx1100_tp_pair_tier(const char* gcn_arch, int n_devices, bool tensor_parallel);
/// What the last apply_arch_defaults() call decided for gfx1100_tp_pair_tier (false before any call).
bool gfx1100_tp_pair_applied();

/// ggml type ids of the i-quants: IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ1_S 19, IQ4_NL 20, IQ3_S 21, IQ2_S 22, IQ4_XS 23, IQ1_M 29.
inline bool ggml_type_is_iq(int t) { return (t >= 16 && t <= 23) || t == 29; }
inline constexpr int kMmqTileCapTpPair = 32;
/// The engine's default MMQ tile cap: kMmqTileCapTpPair on a TP pair (`tp_pair` = gfx1100_tp_pair_applied()) whose pack
/// has at least one expert layer (gate/up or down) of an IQ type, else 0 (llama.cpp's tile-count optimiser: K-quant
/// packs, one card, two cards without TP).  `expert_types`: every layer's gate/up and down ggml type.
inline int mmq_tile_cap_default(bool tp_pair, const std::vector<int>& expert_types) {
    if (!tp_pair) return 0;
    for (int t : expert_types)
        if (ggml_type_is_iq(t)) return kMmqTileCapTpPair;
    return 0;
}
/// The cap in force: a set, non-empty STRATA_PREFILL_MMQ_TILE_ROWS (`env`) always wins, "0" included (= the optimiser);
/// else `engine_default`.  -1 = an env value outside 0 / 16 / 32 / 64 / 96 / 128 (the caller refuses it).
inline int mmq_tile_cap_choose(const char* env, int engine_default) {
    if (env == nullptr || *env == '\0') return engine_default;
    const int n = std::atoi(env);
    return (n == 0 || n == 16 || n == 32 || n == 64 || n == 96 || n == 128) ? n : -1;
}

}  // namespace strata::core
