/*
 * RL6 R20 Native Data-Plane ABI (Single Source of Truth)
 *
 * The gateway decodes and batches DHR1 observations, receives scores and
 * publishes committed chunks. The Python bridge mirrors these layouts.
 * Its CPU player and learner consume different views of the same decisions.
 *
 * Rules:
 *   - Pure little-endian fixed-width POD structs, 64-byte cacheline aligned.
 *   - Zero pointers stored inside POSIX SHM (offsets + generation counters only).
 *   - Compatible with both C99 (_p1v3_fast.c) and C++17 (rl6_native/core sources).
 */
#ifndef STPD_RL6_NATIVE_ABI_H
#define STPD_RL6_NATIVE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RL6_NATIVE_MAGIC          0x303252364C525053ULL /* "SPRL6R20" LE */
#define RL6_NATIVE_ABI_VERSION    4U

#define RL6_MAX_CHUNK_ROWS        32U
#define RL6_OUTCOME_CLASSES       53U
#define RL6_ENTITY_NUM_DIM        36U
#define RL6_GLOBAL_NUM_DIM        22U
#define RL6_ACTION_NUM_DIM        15U
#define RL6_MAX_EPISODE_ID_BYTES  64U
#define RL6_MAX_BUCKETS           16U
#define RL6_MAX_SHARDS            16U
#define RL6_MAX_STAGING_SLOTS     8U

/* Locked DHR1 CommitAck next_flags bits (must match transport.py / C# DirectCommitAck) */
#define RL6_NEXT_FLAG_HAS_SUCCESSOR 1U
#define RL6_NEXT_FLAG_PROBLEM_SAVE  2U
#define RL6_NEXT_FLAG_SAVE_START    4U
#define RL6_NEXT_FLAG_TRUNCATED     8U
#define RL6_NEXT_FLAG_BUDGET_LOSS   16U
#define RL6_NEXT_FLAGS_MASK         31U

/* RowMeta.flags bits */
#define RL6_ROW_FLAG_COMMITTED      (1U << 0)
#define RL6_ROW_FLAG_TERMINAL       (1U << 1)
#define RL6_ROW_FLAG_COMBAT         (1U << 2)
#define RL6_ROW_FLAG_PROBLEM        (1U << 3)
#define RL6_ROW_FLAG_SAVE_START     (1U << 4)
#define RL6_ROW_FLAG_HAS_BOOTSTRAP  (1U << 5)
#define RL6_ROW_FLAG_GREEDY         (1U << 6)
#define RL6_ROW_FLAG_HAS_OUTCOME    (1U << 7)

/* ChunkDescriptor.flags bits */
#define RL6_CHUNK_FLAG_TERMINAL      (1U << 0)
#define RL6_CHUNK_FLAG_HAS_BOUNDARY  (1U << 1)
#define RL6_CHUNK_FLAG_HAS_SNAPSHOT  (1U << 2)
#define RL6_CHUNK_FLAG_AUDIT_SAMPLED (1U << 3)

/* Arm codes */
#define RL6_ARM_CONTROL 0U
#define RL6_ARM_GREEDY  1U

/* RegionHeader.state codes */
#define RL6_REGION_INIT     0U
#define RL6_REGION_RUNNING  1U
#define RL6_REGION_DRAINING 2U
#define RL6_REGION_CLOSED   3U

/*
 * Fixed 64-byte aligned header at byte offset 0 of the POSIX SHM region.
 * Atomic fields (write_chunk_seq, arena_write_offset, consumed_chunk_seq,
 * state, published_policy_version) are accessed via C++ std::atomic_ref or
 * __atomic builtins with acquire/release ordering across processes.
 */
typedef struct
#ifdef __cplusplus
alignas(64)
#endif
Rl6RegionHeader {
    uint64_t magic;
    uint32_t abi_version;
    uint32_t header_bytes;
    uint64_t schema_hash_u64;
    uint64_t encoder_sha_u64;
    uint64_t vocab_version_token;
    uint64_t run_id_hi;
    uint64_t run_id_lo;
    uint64_t region_bytes;

    /* Layout offsets & capacities (immutable after creation) */
    uint64_t chunk_ring_offset;
    uint64_t chunk_ring_capacity; /* power of 2, number of Rl6ChunkDescriptor slots */
    uint64_t arena_offset;
    uint64_t arena_bytes;         /* total circular arena bytes */
    uint64_t created_monotonic_ns;
    uint32_t max_policy_lag;
    uint32_t outcome_classes;

    /* Cacheline-separated cross-process atomics */
    uint64_t _pad0[4];
    uint64_t write_chunk_seq;     /* producer release-increments AFTER writing ChunkDescriptor */
    uint64_t arena_write_cursor;  /* monotonic byte cursor in arena (mod arena_bytes) */
    uint64_t published_policy_version;
    uint32_t state;               /* RL6_REGION_* */
    uint32_t producer_pid;
    uint64_t _pad1[4];
    uint64_t consumed_chunk_seq;  /* consumer release-advances AFTER reading chunk */
    uint64_t arena_safe_tail;     /* lowest monotonic byte offset still needed by consumers */
    uint64_t _pad2[6];
} Rl6RegionHeader;

/*
 * Compact row metadata stored at the start of every decoded row in the SHM arena.
 * Immediately followed by the packed variable-length payload (8-byte aligned sections):
 *   1. entity_kind[E]      uint16_t
 *   2. entity_def[E]       uint32_t
 *   3. entity_zone[E]      uint16_t
 *   4. entity_flags[E]     uint32_t
 *   5. entity_pos[E]       int32_t
 *   6. pos_mask[E]         uint8_t
 *   7. scene_valid[E]      uint8_t
 *   8. entity_nums[E*36]   float
 *   9. entity_num_mask[E*36] int8_t
 *  10. global_nums[22]     float
 *  11. global_mask[22]     int8_t
 *  12. action_kind[A]      uint16_t
 *  13. action_src[A]       int32_t
 *  14. action_dst[A]       int32_t
 *  15. action_valid[A]     uint8_t
 *  16. action_nums[A*15]   float
 *  17. action_num_mask[A*15] int8_t
 *  18. outcome_probs[53]   float
 */
typedef struct
#ifdef __cplusplus
alignas(64)
#endif
Rl6RowMeta {
    uint64_t connection_epoch;
    uint64_t receipt_id;
    uint64_t episode_key;
    uint64_t snapshot_id;
    uint64_t next_snapshot_id;
    uint64_t control_token;
    uint64_t policy_version;

    uint32_t step_index;
    uint32_t action_index;
    uint32_t generation;
    uint32_t payload_bytes;     /* bytes AFTER Rl6RowMeta */
    uint32_t payload_crc32;     /* IEEE CRC-32 of packed payload */
    uint32_t next_flags;        /* raw CommitAck next_flags */

    uint16_t entity_count;      /* E >= 1 */
    uint16_t action_count;      /* A >= 1 */
    uint16_t catalog_len;       /* sum(action_valid) */
    uint16_t outcome_class;

    uint8_t arm;                /* RL6_ARM_CONTROL / RL6_ARM_GREEDY */
    uint8_t ascension;          /* 0..10 */
    uint8_t commit_status;      /* DirectReceiptStatus */
    uint8_t flags;              /* RL6_ROW_FLAG_* */

    int32_t floor;
    int32_t bosses_cleared;

    float old_logp;
    float value;
    float reward;
    float hp_target;
    float weight;               /* 1.0 or B2 problem weight */

    uint32_t source_shard;
    float step_fraction;        /* delivered steps / budget before this decision, or 0 */
    uint32_t _reserved[2];
} Rl6RowMeta;

static inline size_t rl6_align8(size_t n) {
    return (n + 7U) & ~((size_t)7U);
}

typedef struct Rl6CompactLayout {
    size_t off_entity_kind;
    size_t off_entity_def;
    size_t off_entity_aux_def;
    size_t off_entity_zone;
    size_t off_entity_flags;
    size_t off_entity_pos;
    size_t off_pos_mask;
    size_t off_scene_valid;
    size_t off_entity_nums;
    size_t off_entity_num_mask;
    size_t off_global_nums;
    size_t off_global_mask;
    size_t off_action_kind;
    size_t off_action_src;
    size_t off_action_dst;
    size_t off_action_valid;
    size_t off_action_nums;
    size_t off_action_num_mask;
    size_t off_outcome_probs;
    size_t payload_bytes;
    size_t total_row_bytes; /* aligned to 64 bytes */
} Rl6CompactLayout;

static inline Rl6CompactLayout rl6_compact_layout(uint16_t E, uint16_t A) {
    Rl6CompactLayout L;
    size_t e = (size_t)E;
    size_t a = (size_t)A;
    size_t cur = 0;

    L.off_entity_kind     = cur; cur = rl6_align8(cur + e * sizeof(uint16_t));
    L.off_entity_def      = cur; cur = rl6_align8(cur + e * sizeof(uint32_t));
    L.off_entity_aux_def  = cur; cur = rl6_align8(cur + e * sizeof(uint32_t));
    L.off_entity_zone     = cur; cur = rl6_align8(cur + e * sizeof(uint16_t));
    L.off_entity_flags    = cur; cur = rl6_align8(cur + e * sizeof(uint32_t));
    L.off_entity_pos      = cur; cur = rl6_align8(cur + e * sizeof(int32_t));
    L.off_pos_mask        = cur; cur = rl6_align8(cur + e * sizeof(uint8_t));
    L.off_scene_valid     = cur; cur = rl6_align8(cur + e * sizeof(uint8_t));
    L.off_entity_nums     = cur; cur = rl6_align8(cur + e * RL6_ENTITY_NUM_DIM * sizeof(float));
    L.off_entity_num_mask = cur; cur = rl6_align8(cur + e * RL6_ENTITY_NUM_DIM * sizeof(int8_t));
    L.off_global_nums     = cur; cur = rl6_align8(cur + RL6_GLOBAL_NUM_DIM * sizeof(float));
    L.off_global_mask     = cur; cur = rl6_align8(cur + RL6_GLOBAL_NUM_DIM * sizeof(int8_t));
    L.off_action_kind     = cur; cur = rl6_align8(cur + a * sizeof(uint16_t));
    L.off_action_src      = cur; cur = rl6_align8(cur + a * sizeof(int32_t));
    L.off_action_dst      = cur; cur = rl6_align8(cur + a * sizeof(int32_t));
    L.off_action_valid    = cur; cur = rl6_align8(cur + a * sizeof(uint8_t));
    L.off_action_nums     = cur; cur = rl6_align8(cur + a * RL6_ACTION_NUM_DIM * sizeof(float));
    L.off_action_num_mask = cur; cur = rl6_align8(cur + a * RL6_ACTION_NUM_DIM * sizeof(int8_t));
    L.off_outcome_probs   = cur; cur = rl6_align8(cur + RL6_OUTCOME_CLASSES * sizeof(float));

    L.payload_bytes = cur;
    L.total_row_bytes = (sizeof(Rl6RowMeta) + cur + 63U) & ~((size_t)63U);
    return L;
}

/*
 * Immutable committed chunk descriptor published into the POSIX SHM Chunk Ring.
 * Invariants:
 *   - 1 <= row_count <= RL6_MAX_CHUNK_ROWS (32)
 *   - All rows are committed, contiguous step_index, single policy_version
 *   - Either RL6_CHUNK_FLAG_TERMINAL is set, OR RL6_CHUNK_FLAG_HAS_BOUNDARY is
 *     set with a real committed successor's boundary_probs & bootstrap_value.
 */
typedef struct
#ifdef __cplusplus
alignas(64)
#endif
Rl6ChunkDescriptor {
    uint64_t chunk_id;
    uint64_t episode_key;
    uint64_t policy_version;
    uint64_t first_step;
    uint64_t created_ns;
    uint64_t successor_snapshot_id;

    uint32_t row_count;
    uint32_t flags;             /* RL6_CHUNK_FLAG_* */
    uint32_t descriptor_crc32;  /* CRC-32 over header fields + row_offsets + boundary */
    uint32_t source_shard;

    uint64_t row_offsets[RL6_MAX_CHUNK_ROWS];     /* monotonic arena offset; byte_pos = off % arena_bytes */
    uint32_t row_generations[RL6_MAX_CHUNK_ROWS]; /* must match Rl6RowMeta.generation */
    uint32_t row_total_bytes[RL6_MAX_CHUNK_ROWS]; /* exact total_row_bytes for bounds check */

    float boundary_probs[RL6_OUTCOME_CLASSES];
    float bootstrap_value;
    uint64_t max_policy_version;                  /* max row policy_version in mixed-version chunk (policy_version = min) */

    char episode_id[RL6_MAX_EPISODE_ID_BYTES];    /* NUL-terminated exact trajectory_id */
} Rl6ChunkDescriptor;

/*
 * Zero-copy pointer bundle for pre-allocated pinned Rl6GpuBatch staging buffers.
 * Exact dtypes match Python Rl6GpuBatch (int64/float32/int8/bool).
 */
typedef struct Rl6DenseBatchPtrs {
    int64_t *entity_kind;       /* [B, S] */
    int64_t *entity_def;        /* [B, S] */
    int64_t *entity_aux_def;    /* [B, S] */
    int64_t *entity_zone;       /* [B, S] */
    int64_t *entity_flags;      /* [B, S] */
    float   *entity_nums;       /* [B, S, 36] */
    int8_t  *entity_num_mask;   /* [B, S, 36] */
    uint8_t *scene_valid;       /* [B, S] (bool) */
    int64_t *entity_pos;        /* [B, S] */
    uint8_t *pos_mask;          /* [B, S] (bool) */
    float   *global_nums;       /* [B, 22] */
    int8_t  *global_mask;       /* [B, 22] */
    int64_t *action_kind;       /* [B, A] */
    int64_t *action_src_idx;    /* [B, A] */
    int64_t *action_dst_idx;    /* [B, A] */
    float   *action_nums;       /* [B, A, 15] */
    int8_t  *action_num_mask;   /* [B, A, 15] */
    uint8_t *action_valid;      /* [B, A] (bool) */
    int64_t *floor;             /* [B] */
    int64_t *bosses_cleared;    /* [B] */
    int64_t *ascension;         /* [B] */
    float   *step_fraction;     /* [B] */
} Rl6DenseBatchPtrs;

/*
 * Returned by C++ scheduler to the single Python GPU owner thread.
 */
typedef struct Rl6ReadyBatch {
    uint64_t batch_id;
    int32_t  slot_index;        /* staging slot index 0..num_slots-1 */
    int32_t  scene_len;         /* padded bucket S (e.g. 31, 48, 96, 128) */
    int32_t  action_len;        /* padded bucket A (e.g. 8, 16, 32, 64) */
    int32_t  padded_rows;       /* static graph batch tier B (e.g. 32..256) */
    int32_t  valid_rows;        /* real rows 1..padded_rows (tail is valid dummy) */
    uint64_t policy_version;    /* policy_version locked for this entire batch */
} Rl6ReadyBatch;

/*
 * Gateway configuration passed from Python at startup.
 */
typedef struct Rl6GatewayConfig {
    const char *bind_host;      /* e.g. "0.0.0.0" or "127.0.0.1" */
    uint16_t    bind_port;      /* 0 = ephemeral */
    const char *unix_path;      /* optional Unix socket path if bind_host is NULL */
    const char *shm_name;       /* POSIX shm name (e.g. "/rl6_r20_<run>") or file path */
    uint64_t    shm_arena_bytes;
    uint64_t    chunk_ring_capacity; /* power of 2 */
    uint64_t    schema_hash_u64;
    uint64_t    encoder_sha_u64;
    uint64_t    vocab_version_token;
    const int32_t *vocab_namespace_sizes;
    const char *const *vocab_field_paths;
    int32_t     vocab_field_count;
    int32_t     num_io_shards;       /* default 8 */
    int32_t     num_decode_workers;  /* default 6 (0 = decode inline on shard) */
    int32_t     max_batch_rows;      /* default 256 */
    int32_t     hot_target_rows;     /* default 192 */
    double      hot_max_wait_ms;     /* default 2.5 */
    double      cold_max_wait_ms;    /* default 5.0 */
    int32_t     action_bucket_8;     /* 1 = enable (31,8)/(48,8)/(96,8); 0 = map <=8 to 16 */
    int32_t     episode_chunk_steps; /* default 32 */
    uint32_t    max_policy_lag;      /* default 6 */
    double      temperature;         /* default 1.0 */
    double      greedy_worker_fraction; /* default 0.05 */
    int32_t     all_greedy;          /* 1 = force greedy on all connections */
    uint64_t    sampling_seed;
    const char *page_prefix;         /* e.g. "r20" */
    const float *reward_table_11x53; /* 11 * 53 float32 expected reward per (asc, class) */
    int32_t     verify_crc;          /* 1 */
    int32_t     verify_digests;      /* 1 */
    int32_t     audit_sample_modulus;/* 256 = sample 1/256 chunks; 0 = off */
    uint32_t    step_budget;         /* 0 disables the clock. Uses the original padding. */
    const char *episode_log_path;    /* optional JSONL path */
} Rl6GatewayConfig;

/*
 * Non-overlapping gateway + scheduler runtime telemetry snapshot.
 */
typedef struct Rl6GatewayStats {
    uint64_t connections_accepted;
    uint64_t connections_active;
    uint64_t decides_received;
    uint64_t decides_delivered;
    uint64_t decides_refused;
    uint64_t commit_acks_received;
    uint64_t commit_acks_delivered;
    uint64_t commit_acks_rejected;
    uint64_t greedy_commits_acked;
    uint64_t trained_commits_acked;
    uint64_t chunks_published;
    uint64_t chunk_rows_published;
    uint64_t unanchored_tail_rows_dropped;
    uint64_t episode_gaps;
    uint64_t batches_dispatched;
    uint64_t batches_completed;
    uint64_t total_valid_rows_forwarded;
    uint64_t total_padded_rows_forwarded;
    uint64_t policy_version;
    uint64_t backpressure_events;
    uint64_t arena_bytes_used;
    uint64_t arena_bytes_capacity;
    uint64_t episode_log_rows;
    uint64_t audit_chunks_emitted;
    uint64_t protocol_errors;
    uint64_t unknown_text_fallbacks;

    /* Cumulative latency sums in microseconds (divide by counts for exact means) */
    uint64_t sum_decode_us;
    uint64_t sum_queue_wait_us;
    uint64_t sum_gather_us;
    uint64_t sum_gpu_wait_us;
    uint64_t sum_score_reply_us;
    uint64_t sum_frame_to_write_us;
    uint64_t max_frame_to_write_us;
    uint64_t sum_commit_ack_us;
    uint64_t sum_reply_to_ack_us;
    uint64_t sum_ack_to_next_decide_us;
    uint64_t timeline_reply_to_ack_count;
    uint64_t timeline_ack_to_decide_count;
    uint64_t bucket_batch_counts[RL6_MAX_BUCKETS];
    uint64_t bucket_row_counts[RL6_MAX_BUCKETS];

    /* Explicit decides_refused breakdown (sum == decides_refused). */
    uint64_t refused_protocol;
    uint64_t refused_unknown_text;
    uint64_t refused_oversize;
    uint64_t refused_backpressure;
    uint64_t refused_scheduler;
    uint64_t refused_scorer;

    /* R24: dimension breakdown of refused_oversize.  Every oversize refusal
     * increments refused_oversize once; each exceeded dimension increments its
     * sub-counter (a row over both limits increments both). */
    uint64_t refused_oversize_entities;
    uint64_t refused_oversize_actions;

    /* R24: largest decoded shape observed (including refused oversize rows). */
    uint64_t max_entity_count;
    uint64_t max_action_count;
} Rl6GatewayStats;

#ifdef __cplusplus
static_assert(sizeof(Rl6RegionHeader) % 64 == 0, "Rl6RegionHeader must be 64B aligned");
static_assert(sizeof(Rl6RowMeta) % 64 == 0, "Rl6RowMeta must be 64B aligned");
static_assert(sizeof(Rl6ChunkDescriptor) % 64 == 0, "Rl6ChunkDescriptor must be 64B aligned");
} /* extern "C" */
#endif

#endif /* STPD_RL6_NATIVE_ABI_H */
