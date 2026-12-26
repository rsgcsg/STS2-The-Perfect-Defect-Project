/*
 * RL6 R20 Read-Only SHM Reader & Multi-Threaded Dense Gather
 *
 * Consumer-side counterpart of Track A's native gateway SHM arena
 * (``shm_arena.cpp``).  Loaded through ctypes (``CDLL`` releases the Python
 * GIL on every call) and compiled into ``_rl6_native`` by ``build.py``.
 *
 * Contracts:
 *   - Pure ``extern "C"`` C++17; no Python.h dependency.
 *   - Chunk ring sequence numbers start at 1.  Chunk ``seq`` lives in slot
 *     ``seq & (chunk_ring_capacity - 1)`` (exact Track A ``publish_chunk``
 *     convention).  ``poll_chunks(from_seq=0)`` is treated as ``from_seq=1``.
 *   - ``descriptor_crc32`` is the IEEE CRC-32 over the descriptor bytes
 *     ``[0, offsetof(Rl6ChunkDescriptor, episode_id))`` with the
 *     ``descriptor_crc32`` field zeroed -- byte-identical to Track A's
 *     ``rl6_native_chunk_crc`` / ``rl6::chunk_descriptor_crc``.
 *   - ``row.payload_crc32`` is the IEEE CRC-32 over the packed payload bytes
 *     immediately after ``Rl6RowMeta`` (``rl6_compact_layout(E, A).payload_bytes``).
 *   - Rank 0 opens with ``allow_consume_ack=1`` (``PROT_READ|PROT_WRITE``) so it
 *     can release-store ``consumed_chunk_seq`` / ``arena_safe_tail``; every
 *     other rank opens through ``rl6_shm_reader_open`` (pure ``PROT_READ``) and
 *     ``rl6_shm_reader_advance_consumed`` fails closed with
 *     ``RL6_SHM_ERR_READ_ONLY``.
 *   - ``close`` never unlinks the producer's SHM region.
 */
#ifndef STPD_RL6_NATIVE_SHM_READER_HPP
#define STPD_RL6_NATIVE_SHM_READER_HPP

#include <stddef.h>
#include <stdint.h>

#include "abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes: >= 0 is success/count, < 0 is a fail-closed rejection. */
#define RL6_SHM_OK                  0
#define RL6_SHM_ERR_INVALID        -1
#define RL6_SHM_ERR_OPEN           -2
#define RL6_SHM_ERR_CORRUPT_CHUNK  -3
#define RL6_SHM_ERR_RING_OVERFLOW  -4
#define RL6_SHM_ERR_CORRUPT_ROW    -5
#define RL6_SHM_ERR_READ_ONLY      -6
#define RL6_SHM_ERR_BOUNDS         -7
#define RL6_SHM_ERR_MISMATCH       -8

/*
 * Flat contiguous NumPy output arrays for ``extract_chunk_rows``.  Every
 * pointer is required and non-null; total rows N is the sum of the supplied
 * descriptors' ``row_count``.  Exact dtypes:
 *   int64  : step, action, outcome_class, ascension, policy_version, flags,
 *            entity_count, action_count, snapshot_id, next_snapshot_id,
 *            row_offsets
 *   float32: old_logp, reward, value, hp_target, weight, outcome_probs[N, 53]
 *   uint32 : row_generations
 */
typedef struct Rl6ExtractedRowPtrs {
    int64_t *step;
    int64_t *action;
    float *old_logp;
    float *reward;
    float *value;
    float *hp_target;
    float *weight;
    int64_t *outcome_class;
    int64_t *ascension;
    int64_t *policy_version;
    int64_t *flags;
    int64_t *entity_count;
    int64_t *action_count;
    int64_t *snapshot_id;
    int64_t *next_snapshot_id;
    float *outcome_probs;      /* [N, 53] */
    int64_t *row_offsets;      /* [N] */
    uint32_t *row_generations; /* [N] */
} Rl6ExtractedRowPtrs;

/*
 * Open a region read-only (pure PROT_READ).  ``shm_name`` follows Track A's
 * naming rule: a leading slash with no second slash (e.g. "/rl6_r20_run") is
 * a POSIX shm name via shm_open(); any other string (including
 * "/dev/shm/rl6-r20-123" or a regular path) is opened with open()+mmap().
 * Validates magic, ABI version, schema hash, encoder SHA and
 * outcome_classes == 53.  Returns NULL and writes a NUL-terminated message to
 * ``err_buf`` on failure.
 */
void *rl6_shm_reader_open(const char *shm_name,
                          uint64_t expected_schema_hash,
                          uint64_t expected_encoder_sha,
                          char *err_buf,
                          size_t err_cap);

/*
 * Same as ``rl6_shm_reader_open`` plus the consumer-ack flag.  When
 * ``allow_consume_ack`` is non-zero the region is mapped
 * ``PROT_READ|PROT_WRITE`` and ``rl6_shm_reader_advance_consumed`` is allowed
 * (Rank 0 only).  When zero the mapping is pure ``PROT_READ``.
 */
void *rl6_shm_reader_open_ex(const char *shm_name,
                             uint64_t expected_schema_hash,
                             uint64_t expected_encoder_sha,
                             int32_t allow_consume_ack,
                             char *err_buf,
                             size_t err_cap);

/*
 * Acquire-load ``write_chunk_seq`` and copy up to ``max_chunks`` immutable
 * descriptors starting at ``from_seq`` into ``out_chunks``.  Every descriptor
 * is CRC-verified and its ``row_count`` must be in [1, RL6_MAX_CHUNK_ROWS].
 * Returns the number of descriptors copied (>= 0) or a negative error code;
 * a corrupt descriptor or a ring overrun rejects the whole call fail-closed.
 * ``out_write_seq`` / ``out_state`` (optional) always receive the observed
 * header values.
 */
int32_t rl6_shm_reader_poll_chunks(void *handle,
                                   uint64_t from_seq,
                                   int32_t max_chunks,
                                   Rl6ChunkDescriptor *out_chunks,
                                   uint64_t *out_write_seq,
                                   uint32_t *out_state);

/*
 * In one GIL-free C++ pass read every row of ``chunks``: validate the row
 * bounds/generation/RL6_ROW_FLAG_COMMITTED/payload CRC-32 and copy the flat
 * output arrays.  Returns total rows extracted (>= 0) or a negative error
 * code with a fail-closed message on the handle.
 */
int32_t rl6_shm_reader_extract_chunk_rows(
    void *handle,
    const Rl6ChunkDescriptor *chunks,
    int32_t num_chunks,
    const Rl6ExtractedRowPtrs *out_ptrs);

/*
 * Pure C++ multi-threaded gather from the mapped arena directly into the
 * caller's pre-allocated pinned ``Rl6DenseBatchPtrs`` buffers.  Rows are
 * gathered into [rows, scene_len] / [rows, action_len] shapes with exact
 * zero padding, explicit 0/1/2 masks and action_src/dst -1 sentinels.  Every
 * row is checked for bounds, RL6_ROW_FLAG_COMMITTED, generation match and
 * catalog width fit; any mismatch returns a negative error code.
 * ``num_threads <= 0`` defaults to 4.
 */
int32_t rl6_shm_reader_gather_microbatch(
    void *handle,
    const uint64_t *row_offsets,
    const uint32_t *row_generations,
    int32_t rows,
    int32_t scene_len,
    int32_t action_len,
    const Rl6DenseBatchPtrs *out_ptrs,
    int32_t num_threads);

/*
 * Rank-0-only release-store of ``header->consumed_chunk_seq`` and
 * ``header->arena_safe_tail`` so the gateway can recycle arena memory.
 * Returns RL6_SHM_ERR_READ_ONLY on a pure PROT_READ handle.
 */
int32_t rl6_shm_reader_advance_consumed(void *handle,
                                        uint64_t consumed_seq,
                                        uint64_t safe_arena_tail);

/* Unmap and close the fd; never unlinks the producer's region. */
void rl6_shm_reader_close(void *handle);

/*
 * Optional helpers (public so Python/Track A tests can prove CRC parity).
 */
uint32_t rl6_shm_reader_chunk_crc32(const Rl6ChunkDescriptor *descriptor);
uint32_t rl6_shm_reader_crc32(const void *data, size_t length);
const char *rl6_shm_reader_last_error(void *handle);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* STPD_RL6_NATIVE_SHM_READER_HPP */
