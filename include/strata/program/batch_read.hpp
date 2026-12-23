// include/strata/program/batch_read.hpp - how --batch reads a prompt in pieces (header-only: it is arithmetic).
//
// A prompt read with --batch stops between two pieces to (a) let the slots decode and (b) look for a BYIELD (a
// shorter request is waiting).  By default the pieces use whole chunks. A single-card text read can opt into
// smaller aligned pieces while the allocation stays the same.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstddef>

namespace strata::program {

// One observation per full prefill chunk. Keep this on the engine thread:
// a yielded read resumes in a new admission, but on the same card.
struct DecodePace {
    double ms_per_token = 0;

    void observe(int64_t tokens, double ms) {
        if (tokens <= 0 || ms <= 0) return;
        const double sample = ms / tokens;
        ms_per_token = ms_per_token > 0 ? 0.75 * ms_per_token + 0.25 * sample : sample;
    }

    // Bound the up-front delay to half the predicted prefill time. On a cold
    // engine a short probe is enough: learn the chunk cost before lending more.
    double ceiling(int64_t tokens) const {
        return ms_per_token > 0 ? std::min(4000.0, 0.5 * tokens * ms_per_token) : 125.0;
    }

    // Re-evaluate at window boundaries using the observed decode rate.
    double budget(int64_t tokens, int64_t piece, double share, int64_t initial,
                  int64_t remaining, double elapsed) const {
        const double limit = ceiling(tokens);
        if (remaining <= 0 || elapsed >= limit) return elapsed;
        if (elapsed < 125) return std::min(limit, 125.0);
        if (remaining >= initial) return elapsed;
        const double tail = elapsed * remaining / (initial - remaining);
        const double next = tokens > piece ? piece * ms_per_token * share : 0.0;
        // A short reply can avoid an entire prefill chunk. Test total time,
        // not just the tail, so longer streams still yield as they progress.
        const double total = elapsed + tail;
        if (total <= std::max(next, 0.5 * limit)) return std::min(limit, total);
        // A reply that cannot plausibly finish through the next interleave
        // should progress on the normal schedule, not hold the reader up.
        if (total > 1.5 * (limit + next)) return elapsed;
        return std::min(limit, elapsed + std::max(0.0, tail - 0.75 * next));
    }
};

// A single-card admission can delay its first large read once. Spend the budget in
// whole decode windows so we never leave a partially committed slot behind.
struct DecodeFirst {
    int milliseconds;

    template<class Ready, class Step, class Now>
    bool before_read(int64_t tokens, Ready ready, Step step, Now now) {
        if (milliseconds <= 0 || tokens < 4096 || !ready()) return true;
        const auto deadline = now() + milliseconds;
        milliseconds = 0;
        do {
            if (!step()) return false;
        } while (now() < deadline && ready());
        return true;
    }
};

/// Tokens of the next piece of a --batch prompt read, or 0 for "the whole rest in one run".
///   beside_slots: some slot is decoding (its windows run between the pieces)
///   layer_split / piped: the read goes through a layer split's stages / the pipelined groups
///   chunks_per_piece: for a layer split with no slot decoding, the pieces' length in chunks (0: one run)
/// A layer split reads its stages as a pipeline over one run's chunks, so a piece costs a pipeline fill; with slots
/// decoding the pieces are single chunks anyway.  With no slot decoding a piece is `chunks_per_piece` chunks: long
/// enough to keep the pipeline full, short enough that a BYIELD is taken within a few chunks (it used to wait for the
/// whole prompt, and the long prompt then held its slot: "ERR BGEN: no such free slot" for the request that should
/// have taken over).
inline int64_t batch_read_piece(bool batch, bool piped, bool layer_split, bool beside_slots, int64_t chunk,
                                int64_t chunks_per_piece) {
    if (!batch || piped) return 0;
    chunk = std::max<int64_t>(chunk, 1);
    if (!layer_split || beside_slots) return chunk;
    return chunks_per_piece > 0 ? chunk * chunks_per_piece : 0;
}

// Keep a short first scheduling interval for a new long prompt. After that,
// spend the whole buffer unless a reply is actually streaming. The caller
// retains the original allocation and the alignment of interior boundaries.
inline int64_t interactive_piece(int64_t full, int64_t cap, int64_t remaining,
                                 bool first, bool streaming) {
    if (!cap || cap >= full || (!streaming && (!first || remaining <= full)))
        return full;
    return cap;
}

/// What a configuration has that keeps the concurrent read (STRATA_PIPED_CONCURRENT=1) off.
struct ConcurrentReadSetup {
    bool prefill_help = false;      ///< STRATA_PREFILL_HELP: the idle stage's help allocates on the read's thread
    bool split_mtp_batch = false;   ///< STRATA_SPLIT_MTP_BATCH: the batched draft K/V frees there (a free waits)
    bool fs_slots = false;          ///< STRATA_FS_SLOTS (Foresight swap space): serving a doorbell makes a CUDA call
    bool pcie_dma = false;          ///< --pcie-mode dma: the same (its copies)
    bool helper_caches = false;     ///< --expert-cache-device1..3 (and --remote-expert-opt on them), a prompt source of
                                    ///< its own; --remote-expert-opt alone is inert on a plain layer split
    bool staged_source = false;     ///< the GGUF source stages its blobs (in place, unbuffered, STRATA_IO_PREFETCH):
                                    ///< it recycles the buffers it hands out, one thread at a time
    bool other_source = false;      ///< an expert source that is neither the GGUF source nor the arena
};

// With swaps and loans disabled, neither reader needs a recycled staging
// buffer if every GPU miss already has a stable host address.
template<class Resident>
inline bool stable_misses(const int32_t* slots, std::size_t count, int64_t layers, int64_t experts, Resident resident) {
    if (!slots || layers <= 0 || experts <= 0 || count / experts != (std::size_t) layers || count % experts) return false;
    for (std::size_t i = 0; i < count; ++i)
        if (slots[i] < 0 && !resident(i / experts, i % experts)) return false;
    return true;
}

// Count time already spent advancing slots towards the regular decode slice.
inline double uncovered_decode_ms(double share, double read_ms, double concurrent_ms) {
    return std::max(0.0, share * read_ms - concurrent_ms);
}

/// Why the concurrent read stays off with `s` (the first reason, for the log line), or nullptr when it can run.
inline const char* concurrent_read_off(const ConcurrentReadSetup& s) {
    if (s.prefill_help) return "STRATA_PREFILL_HELP";
    if (s.split_mtp_batch) return "STRATA_SPLIT_MTP_BATCH";
    if (s.fs_slots) return "STRATA_FS_SLOTS";
    if (s.pcie_dma) return "--pcie-mode dma";
    if (s.helper_caches) return "the helper caches (--expert-cache-device1..3)";
    if (s.staged_source)
        return "an expert source that stages its blobs (the GGUF in place, unbuffered, STRATA_IO_PREFETCH)";
    if (s.other_source) return "this expert source";
    return nullptr;
}

/// Tokens of the next piece of a prompt read on the pipelined slot groups (--batch-groups > 1 on a layer split, #1906),
/// or 0 for "the whole rest in one run" (the opt-in is off).
///   piece_tokens: STRATA_PIPED_READ_PIECE, rounded down to whole chunks (at least one, at most kPipedMaxChunks)
/// A piece is one pipelined run over its chunks, so the stages stay overlapped inside it and only its end drains the
/// pipeline.  At a piece's end the decoding slots decode, and a waiting shorter request can take over (BYIELD), as
/// between the pieces of a read off the pipeline.
inline constexpr int64_t kPipedMaxChunks = 32;
inline int64_t piped_read_piece(int64_t piece_tokens, int64_t chunk) {
    if (piece_tokens <= 0) return 0;
    chunk = std::max<int64_t>(chunk, 1);
    return std::clamp<int64_t>(piece_tokens / chunk, 1, kPipedMaxChunks) * chunk;
}

/// The slots' decode time between two pieces: share x the piece's time (STRATA_BATCH_DECODE_SHARE, the rule the
/// one-GPU path uses between chunks), at most cap_ms (STRATA_PIPED_DECODE_MAX_MS; <= 0: no cap), at least floor_ms
/// (STRATA_PIPED_DECODE_MIN_MS).
inline double piped_decode_budget_ms(double piece_ms, double share, double cap_ms, double floor_ms) {
    double b = std::max(0.0, share) * std::max(0.0, piece_ms);
    if (cap_ms > 0.0) b = std::min(b, cap_ms);
    return std::max(b, std::max(0.0, floor_ms));
}

/// Prompts arriving back to back: a piecewise read that starts within kPipedLeadInWindowMs + budget_ms of the
/// previous piecewise read's end first gives the slots one decode budget (otherwise they stop for both reads).
///   ms_since_prev_end: < 0 when there was no piecewise read yet
inline constexpr double kPipedLeadInWindowMs = 1000.0;
inline bool piped_read_lead_in(bool enabled, bool beside_slots, double ms_since_prev_end, double budget_ms) {
    return enabled && beside_slots && ms_since_prev_end >= 0.0 &&
           ms_since_prev_end <= kPipedLeadInWindowMs + std::max(0.0, budget_ms);
}

}  // namespace strata::program
