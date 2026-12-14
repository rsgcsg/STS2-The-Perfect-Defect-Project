#ifndef STPD_RL6_NATIVE_P1V3_COMPACT_HPP
#define STPD_RL6_NATIVE_P1V3_COMPACT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "abi.h"

namespace rl6 {

constexpr uint64_t kP1v3DefaultSchemaHash = 0x797F4BCDD881E8FAULL;

struct CompactDecodeParams {
    uint64_t schema_hash_u64 = 0;
    uint64_t expected_vocab_version = 0;
    int32_t have_vocab = 0;
    const int32_t *namespace_sizes = nullptr;
    const char *const *field_paths = nullptr;
    int32_t field_path_count = 0;
    int32_t verify_crc = 1;
    int32_t verify_digests = 1;
    int32_t num_kinds = 64;
    int32_t num_zones = 32;
    int32_t num_flag_bits = 16;
    int32_t vocab_size = 16384;
    int32_t num_action_kinds = 64;
    int32_t max_text_tokens = 512;
};

enum CompactDecodeStatus : int32_t {
    kCompactOk = 0,
    kCompactErrInvalid = -1,
    kCompactErrDecode = -2,
    kCompactErrUnknownText = -3,
    kCompactErrPythonFallback = -4,
    kCompactErrBufferTooSmall = -5,
    kCompactErrBounds = -6,
    kCompactErrOom = -7
};

struct CompactDecodeOutcome {
    int32_t status = kCompactOk;
    int32_t p1v3_error = 0;
    int32_t error_row = -1;
    uint32_t total_row_bytes = 0;
    uint16_t entities = 0;
    uint16_t actions = 0;
};

int32_t decode_one_compact_into_vector(const uint8_t *frame,
                                       size_t frame_len,
                                       const CompactDecodeParams &params,
                                       std::vector<uint8_t> &out_row,
                                       CompactDecodeOutcome &outcome);

int32_t decode_one_compact_to_buffer(const uint8_t *frame,
                                     size_t frame_len,
                                     const CompactDecodeParams &params,
                                     uint8_t *out_row,
                                     size_t out_capacity,
                                     CompactDecodeOutcome &outcome);

struct CompactRowView {
    const uint8_t *row_bytes = nullptr;
    const uint8_t *payload = nullptr;
    Rl6RowMeta meta{};
    Rl6CompactLayout layout{};
    uint16_t entities = 0;
    uint16_t actions = 0;
};

bool compact_row_view(const uint8_t *row_bytes,
                      size_t total_row_bytes,
                      CompactRowView &out);

/* Safe little-endian unaligned metadata write into a compact row buffer. */
void compact_store_meta(uint8_t *row_bytes, const Rl6RowMeta &meta);

void read_outcome_probs(const CompactRowView &view,
                        float out[RL6_OUTCOME_CLASSES]);
void write_outcome_probs(uint8_t *row_bytes,
                         const CompactRowView &view,
                         const float probs[RL6_OUTCOME_CLASSES]);

/*
 * Zero-copy-style gather from compact rows into one pinned dense batch.
 * Destination columns [E..scene_len) and [A..action_len) are padded; dummy
 * tail rows [valid_rows..padded_rows) are valid zero rows with scene_valid[0]
 * and action_valid[0] set and action_src/dst = -1.
 */
int32_t gather_compact_rows(const CompactRowView *rows,
                            int32_t valid_rows,
                            int32_t padded_rows,
                            int32_t scene_len,
                            int32_t action_len,
                            const Rl6DenseBatchPtrs &dst);

} /* namespace rl6 */

#endif /* STPD_RL6_NATIVE_P1V3_COMPACT_HPP */
