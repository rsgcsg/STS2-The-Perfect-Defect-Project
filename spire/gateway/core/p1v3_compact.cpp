#include "p1v3_compact.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#include "shm_arena.hpp"

namespace rl6 {

/* Exact mirror of the private P1v3FastBuffers struct in _p1v3_fast.c. */
typedef struct P1v3FastBuffers {
    int64_t *entity_kind;
    int64_t *entity_def;
    int64_t *entity_aux_def;
    int64_t *entity_zone;
    int64_t *entity_flags;
    float *entity_nums;
    int8_t *entity_num_mask;
    uint8_t *scene_valid;
    int64_t *entity_pos;
    uint8_t *pos_mask;
    float *global_nums;
    int8_t *global_mask;
    int64_t *action_kind;
    int64_t *action_src;
    int64_t *action_dst;
    float *action_nums;
    int8_t *action_num_mask;
    uint8_t *action_valid;
    int64_t *floor;
    int64_t *bosses;
    int64_t *ascension;
    int64_t *text_ids;
    int32_t *text_counts;
    int64_t *text_owners;
    uint8_t *has_unknown_text;
    uint8_t *needs_python_fallback;
} P1v3FastBuffers;

extern "C" int32_t p1v3_scan_batch(const uint8_t *const *frames,
                                   const size_t *lengths,
                                   int32_t batch,
                                   uint64_t expected_schema_hash,
                                   int32_t *out_entity_counts,
                                   int32_t *out_action_counts,
                                   int32_t *out_text_capacity,
                                   int32_t *out_error_row);
extern "C" int32_t p1v3_decode_batch_to_dense(
    const uint8_t *const *frames,
    const size_t *lengths,
    int32_t batch,
    uint64_t expected_schema_hash,
    uint64_t expected_vocab_version,
    int32_t have_vocab,
    int32_t verify_crc,
    int32_t verify_digests,
    const int32_t *namespace_sizes,
    const char *const *field_paths,
    int32_t field_path_count,
    int32_t scene_len,
    int32_t action_len,
    int32_t num_kinds,
    int32_t num_zones,
    int32_t num_flag_bits,
    int32_t vocab_size,
    int32_t num_action_kinds,
    int32_t max_text_tokens,
    int32_t text_capacity,
    P1v3FastBuffers *out,
    int32_t *out_entity_counts,
    int32_t *out_action_counts,
    int32_t *out_text_count,
    int32_t *out_error_row,
    int32_t *shared_text_count,
    int32_t row_base);

namespace {

constexpr int32_t kP1v3ErrVocabulary = 12;
constexpr size_t kMaxCompactRowBytes = 64ULL << 20;

uint16_t rd_u16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) |
           (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd_u32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int32_t rd_i32(const uint8_t *p) {
    const uint32_t raw = rd_u32(p);
    int32_t value = 0;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
}

uint64_t rd_u64(const uint8_t *p) {
    uint64_t value = 0;
    for (int i = 7; i >= 0; --i) {
        value = (value << 8) | static_cast<uint64_t>(p[i]);
    }
    return value;
}

void wr_u16(uint8_t *p, uint16_t value) {
    p[0] = static_cast<uint8_t>(value & 0xFFU);
    p[1] = static_cast<uint8_t>((value >> 8) & 0xFFU);
}

void wr_u32(uint8_t *p, uint32_t value) {
    p[0] = static_cast<uint8_t>(value & 0xFFU);
    p[1] = static_cast<uint8_t>((value >> 8) & 0xFFU);
    p[2] = static_cast<uint8_t>((value >> 16) & 0xFFU);
    p[3] = static_cast<uint8_t>((value >> 24) & 0xFFU);
}

void wr_i32(uint8_t *p, int32_t value) {
    uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    wr_u32(p, raw);
}

struct DecodeScratch {
    std::vector<int64_t> entity_kind;
    std::vector<int64_t> entity_def;
    std::vector<int64_t> entity_aux_def;
    std::vector<int64_t> entity_zone;
    std::vector<int64_t> entity_flags;
    std::vector<float> entity_nums;
    std::vector<int8_t> entity_num_mask;
    std::vector<uint8_t> scene_valid;
    std::vector<int64_t> entity_pos;
    std::vector<uint8_t> pos_mask;
    std::vector<float> global_nums;
    std::vector<int8_t> global_mask;
    std::vector<int64_t> action_kind;
    std::vector<int64_t> action_src;
    std::vector<int64_t> action_dst;
    std::vector<float> action_nums;
    std::vector<int8_t> action_num_mask;
    std::vector<uint8_t> action_valid;
    std::vector<int64_t> floor;
    std::vector<int64_t> bosses;
    std::vector<int64_t> ascension;
    std::vector<uint8_t> has_unknown_text;
    std::vector<uint8_t> needs_python_fallback;
    std::vector<int32_t> entity_counts;
    std::vector<int32_t> action_counts;
    std::vector<int64_t> text_ids;
    std::vector<int32_t> text_counts;
    std::vector<int64_t> text_owners;

    void resize(int32_t entities, int32_t actions) {
        const size_t e = static_cast<size_t>(entities);
        const size_t a = static_cast<size_t>(actions);
        entity_kind.resize(e);
        entity_def.resize(e);
        entity_aux_def.resize(e);
        entity_zone.resize(e);
        entity_flags.resize(e);
        entity_nums.resize(e * RL6_ENTITY_NUM_DIM);
        entity_num_mask.resize(e * RL6_ENTITY_NUM_DIM);
        scene_valid.resize(e);
        entity_pos.resize(e);
        pos_mask.resize(e);
        global_nums.resize(RL6_GLOBAL_NUM_DIM);
        global_mask.resize(RL6_GLOBAL_NUM_DIM);
        action_kind.resize(a);
        action_src.resize(a);
        action_dst.resize(a);
        action_nums.resize(a * RL6_ACTION_NUM_DIM);
        action_num_mask.resize(a * RL6_ACTION_NUM_DIM);
        action_valid.resize(a);
        floor.resize(1);
        bosses.resize(1);
        ascension.resize(1);
        has_unknown_text.resize(1);
        needs_python_fallback.resize(1);
        entity_counts.resize(1);
        action_counts.resize(1);
    }

    P1v3FastBuffers buffers() {
        P1v3FastBuffers b{};
        b.entity_kind = entity_kind.data();
        b.entity_def = entity_def.data();
        b.entity_aux_def = entity_aux_def.data();
        b.entity_zone = entity_zone.data();
        b.entity_flags = entity_flags.data();
        b.entity_nums = entity_nums.data();
        b.entity_num_mask = entity_num_mask.data();
        b.scene_valid = scene_valid.data();
        b.entity_pos = entity_pos.data();
        b.pos_mask = pos_mask.data();
        b.global_nums = global_nums.data();
        b.global_mask = global_mask.data();
        b.action_kind = action_kind.data();
        b.action_src = action_src.data();
        b.action_dst = action_dst.data();
        b.action_nums = action_nums.data();
        b.action_num_mask = action_num_mask.data();
        b.action_valid = action_valid.data();
        b.floor = floor.data();
        b.bosses = bosses.data();
        b.ascension = ascension.data();
        b.text_ids = text_ids.empty() ? nullptr : text_ids.data();
        b.text_counts = text_counts.empty() ? nullptr : text_counts.data();
        b.text_owners = text_owners.empty() ? nullptr : text_owners.data();
        b.has_unknown_text = has_unknown_text.data();
        b.needs_python_fallback = needs_python_fallback.data();
        return b;
    }
};

thread_local DecodeScratch g_decode_scratch;

int32_t pack_row_from_scratch(DecodeScratch &scratch,
                              uint16_t entities,
                              uint16_t actions,
                              std::vector<uint8_t> &out_row,
                              CompactDecodeOutcome &outcome) {
    const Rl6CompactLayout layout = rl6_compact_layout(entities, actions);
    if (layout.total_row_bytes > kMaxCompactRowBytes) {
        outcome.status = kCompactErrBounds;
        return outcome.status;
    }
    out_row.assign(layout.total_row_bytes, 0);
    uint8_t *row = out_row.data();
    uint8_t *payload = row + sizeof(Rl6RowMeta);

    const size_t e = entities;
    const size_t a = actions;
    for (size_t i = 0; i < e; ++i) {
        wr_u16(payload + layout.off_entity_kind + i * 2,
               static_cast<uint16_t>(scratch.entity_kind[i]));
        wr_u32(payload + layout.off_entity_def + i * 4,
               static_cast<uint32_t>(scratch.entity_def[i]));
        wr_u32(payload + layout.off_entity_aux_def + i * 4,
               static_cast<uint32_t>(scratch.entity_aux_def[i]));
        wr_u16(payload + layout.off_entity_zone + i * 2,
               static_cast<uint16_t>(scratch.entity_zone[i]));
        wr_u32(payload + layout.off_entity_flags + i * 4,
               static_cast<uint32_t>(scratch.entity_flags[i]));
        wr_i32(payload + layout.off_entity_pos + i * 4,
               static_cast<int32_t>(scratch.entity_pos[i]));
        payload[layout.off_pos_mask + i] = scratch.pos_mask[i];
        payload[layout.off_scene_valid + i] = scratch.scene_valid[i];
    }
    std::memcpy(payload + layout.off_entity_nums, scratch.entity_nums.data(),
                e * RL6_ENTITY_NUM_DIM * sizeof(float));
    std::memcpy(payload + layout.off_entity_num_mask,
                scratch.entity_num_mask.data(),
                e * RL6_ENTITY_NUM_DIM * sizeof(int8_t));
    std::memcpy(payload + layout.off_global_nums, scratch.global_nums.data(),
                RL6_GLOBAL_NUM_DIM * sizeof(float));
    std::memcpy(payload + layout.off_global_mask, scratch.global_mask.data(),
                RL6_GLOBAL_NUM_DIM * sizeof(int8_t));
    for (size_t i = 0; i < a; ++i) {
        wr_u16(payload + layout.off_action_kind + i * 2,
               static_cast<uint16_t>(scratch.action_kind[i]));
        wr_i32(payload + layout.off_action_src + i * 4,
               static_cast<int32_t>(scratch.action_src[i]));
        wr_i32(payload + layout.off_action_dst + i * 4,
               static_cast<int32_t>(scratch.action_dst[i]));
        payload[layout.off_action_valid + i] = scratch.action_valid[i];
    }
    std::memcpy(payload + layout.off_action_nums, scratch.action_nums.data(),
                a * RL6_ACTION_NUM_DIM * sizeof(float));
    std::memcpy(payload + layout.off_action_num_mask,
                scratch.action_num_mask.data(),
                a * RL6_ACTION_NUM_DIM * sizeof(int8_t));
    /* outcome_probs starts zeroed in the packed row; the scorer fills them. */

    uint32_t catalog = 0;
    for (size_t i = 0; i < a; ++i) {
        if (scratch.action_valid[i] != 0) {
            ++catalog;
        }
    }
    Rl6RowMeta meta{};
    meta.entity_count = entities;
    meta.action_count = actions;
    meta.catalog_len = static_cast<uint16_t>(catalog);
    meta.payload_bytes = static_cast<uint32_t>(layout.payload_bytes);
    meta.payload_crc32 = crc32_ieee(payload, layout.payload_bytes);
    meta.ascension = static_cast<uint8_t>(scratch.ascension[0]);
    meta.floor = static_cast<int32_t>(scratch.floor[0]);
    meta.bosses_cleared = static_cast<int32_t>(scratch.bosses[0]);
    std::memcpy(row, &meta, sizeof(Rl6RowMeta));
    outcome.status = kCompactOk;
    outcome.total_row_bytes = static_cast<uint32_t>(layout.total_row_bytes);
    outcome.entities = entities;
    outcome.actions = actions;
    return kCompactOk;
}

} /* namespace */

int32_t decode_one_compact_into_vector(const uint8_t *frame,
                                       size_t frame_len,
                                       const CompactDecodeParams &params,
                                       std::vector<uint8_t> &out_row,
                                       CompactDecodeOutcome &outcome) {
    out_row.clear();
    outcome = CompactDecodeOutcome{};
    if (frame == nullptr || frame_len == 0) {
        outcome.status = kCompactErrInvalid;
        return outcome.status;
    }
    const uint64_t schema = params.schema_hash_u64 != 0
                                ? params.schema_hash_u64
                                : kP1v3DefaultSchemaHash;
    const uint8_t *frames[1] = {frame};
    const size_t lengths[1] = {frame_len};
    int32_t entities = 0;
    int32_t actions = 0;
    int32_t text_capacity = 0;
    int32_t error_row = -1;
    int32_t rc = p1v3_scan_batch(frames, lengths, 1, schema, &entities,
                                 &actions, &text_capacity, &error_row);
    if (rc != 0) {
        outcome.status = kCompactErrDecode;
        outcome.p1v3_error = rc;
        outcome.error_row = error_row;
        return outcome.status;
    }
    if (entities < 1 || actions < 1 || entities > 0xFFFF || actions > 0xFFFF) {
        outcome.status = kCompactErrBounds;
        return outcome.status;
    }
    if (params.expected_vocab_version != 0 && frame_len >= 36) {
        const uint64_t frame_vocab = rd_u64(frame + 28);
        if (frame_vocab != params.expected_vocab_version) {
            outcome.status = kCompactErrDecode;
            outcome.p1v3_error = kP1v3ErrVocabulary;
            outcome.error_row = 0;
            return outcome.status;
        }
    }
    if (params.have_vocab && params.namespace_sizes == nullptr) {
        return kCompactErrInvalid;
    }
    DecodeScratch &scratch = g_decode_scratch;
    scratch.resize(entities, actions);
    if (text_capacity > 0) {
        /* Allocate a minimal 1-token text slot per potential unknown row.
         * Any unknown-definition text either sets has_unknown_text (1-token
         * text) or fails P1V3_ERR_TEXT_TOO_LONG, both of which fail closed. */
        const size_t slots = static_cast<size_t>(text_capacity);
        scratch.text_ids.assign(slots, 0);
        scratch.text_counts.assign(slots, 0);
        scratch.text_owners.assign(slots, 0);
    } else {
        scratch.text_ids.clear();
        scratch.text_counts.clear();
        scratch.text_owners.clear();
    }
    P1v3FastBuffers buffers = scratch.buffers();
    const int32_t have_vocab = params.have_vocab ? 1 : 0;
    uint64_t expected_vocab = params.expected_vocab_version;
    if (have_vocab && expected_vocab == 0 && frame_len >= 36) {
        expected_vocab = rd_u64(frame + 28);
    }
    const char *const *field_paths = params.field_paths;
    int32_t field_path_count = params.field_path_count;
    if (field_paths == nullptr) {
        field_path_count = 0;
    }
    int32_t out_text_count = 0;
    rc = p1v3_decode_batch_to_dense(
        frames, lengths, 1, schema, expected_vocab, have_vocab,
        params.verify_crc ? 1 : 0, params.verify_digests ? 1 : 0,
        params.namespace_sizes, field_paths, field_path_count,
        entities, actions, params.num_kinds, params.num_zones,
        params.num_flag_bits, params.vocab_size, params.num_action_kinds,
        1, text_capacity, &buffers,
        scratch.entity_counts.data(), scratch.action_counts.data(),
        &out_text_count, &error_row, nullptr, 0);
    if (rc == 28) {
        /* P1V3_ERR_TEXT_TOO_LONG: unknown definition text needs the Python
         * fallback; refuse fail-closed as an unknown-text row. */
        outcome.status = kCompactErrUnknownText;
        return outcome.status;
    }
    if (rc != 0) {
        outcome.status = kCompactErrDecode;
        outcome.p1v3_error = rc;
        outcome.error_row = error_row;
        return outcome.status;
    }
    if (scratch.has_unknown_text[0] != 0) {
        outcome.status = kCompactErrUnknownText;
        return outcome.status;
    }
    if (scratch.needs_python_fallback[0] != 0) {
        outcome.status = kCompactErrPythonFallback;
        return outcome.status;
    }
    if (scratch.entity_counts[0] != entities ||
        scratch.action_counts[0] != actions) {
        outcome.status = kCompactErrDecode;
        outcome.p1v3_error = rc;
        outcome.error_row = 0;
        return outcome.status;
    }
    return pack_row_from_scratch(scratch, static_cast<uint16_t>(entities),
                                 static_cast<uint16_t>(actions), out_row,
                                 outcome);
}

int32_t decode_one_compact_to_buffer(const uint8_t *frame,
                                     size_t frame_len,
                                     const CompactDecodeParams &params,
                                     uint8_t *out_row,
                                     size_t out_capacity,
                                     CompactDecodeOutcome &outcome) {
    std::vector<uint8_t> packed;
    const int32_t status =
        decode_one_compact_into_vector(frame, frame_len, params, packed, outcome);
    if (status != kCompactOk) {
        return status;
    }
    if (out_row == nullptr || out_capacity < packed.size()) {
        outcome.status = kCompactErrBufferTooSmall;
        return outcome.status;
    }
    std::memcpy(out_row, packed.data(), packed.size());
    return kCompactOk;
}

bool compact_row_view(const uint8_t *row_bytes,
                      size_t total_row_bytes,
                      CompactRowView &out) {
    if (row_bytes == nullptr || total_row_bytes < sizeof(Rl6RowMeta)) {
        return false;
    }
    Rl6RowMeta meta{};
    std::memcpy(&meta, row_bytes, sizeof(Rl6RowMeta));
    if (meta.entity_count < 1 || meta.action_count < 1) {
        return false;
    }
    const Rl6CompactLayout layout =
        rl6_compact_layout(meta.entity_count, meta.action_count);
    if (meta.payload_bytes != layout.payload_bytes) {
        return false;
    }
    if (layout.total_row_bytes > kMaxCompactRowBytes) {
        return false;
    }
    if (total_row_bytes < layout.total_row_bytes) {
        return false;
    }
    out.row_bytes = row_bytes;
    out.payload = row_bytes + sizeof(Rl6RowMeta);
    out.meta = meta;
    out.layout = layout;
    out.entities = meta.entity_count;
    out.actions = meta.action_count;
    return true;
}

void compact_store_meta(uint8_t *row_bytes, const Rl6RowMeta &meta) {
    std::memcpy(row_bytes, &meta, sizeof(Rl6RowMeta));
}

void read_outcome_probs(const CompactRowView &view,
                        float out[RL6_OUTCOME_CLASSES]) {
    std::memcpy(out, view.payload + view.layout.off_outcome_probs,
                RL6_OUTCOME_CLASSES * sizeof(float));
}

void write_outcome_probs(uint8_t *row_bytes,
                         const CompactRowView &view,
                         const float probs[RL6_OUTCOME_CLASSES]) {
    uint8_t *payload = row_bytes + sizeof(Rl6RowMeta);
    std::memcpy(payload + view.layout.off_outcome_probs, probs,
                RL6_OUTCOME_CLASSES * sizeof(float));
}

int32_t gather_compact_rows(const CompactRowView *rows,
                            int32_t valid_rows,
                            int32_t padded_rows,
                            int32_t scene_len,
                            int32_t action_len,
                            const Rl6DenseBatchPtrs &dst) {
    if ((valid_rows > 0 && rows == nullptr) || valid_rows < 0 ||
        padded_rows < valid_rows || padded_rows <= 0 ||
        scene_len <= 0 || action_len <= 0) {
        return kCompactErrInvalid;
    }
    if (dst.entity_kind == nullptr || dst.entity_def == nullptr ||
        dst.entity_aux_def == nullptr ||
        dst.entity_zone == nullptr || dst.entity_flags == nullptr ||
        dst.entity_nums == nullptr || dst.entity_num_mask == nullptr ||
        dst.scene_valid == nullptr || dst.entity_pos == nullptr ||
        dst.pos_mask == nullptr || dst.global_nums == nullptr ||
        dst.global_mask == nullptr || dst.action_kind == nullptr ||
        dst.action_src_idx == nullptr || dst.action_dst_idx == nullptr ||
        dst.action_nums == nullptr || dst.action_num_mask == nullptr ||
        dst.action_valid == nullptr || dst.floor == nullptr ||
        dst.bosses_cleared == nullptr || dst.ascension == nullptr ||
        dst.step_fraction == nullptr) {
        return kCompactErrInvalid;
    }
    const size_t S = static_cast<size_t>(scene_len);
    const size_t A = static_cast<size_t>(action_len);
    for (int32_t r = 0; r < valid_rows; ++r) {
        if (rows[r].entities < 1 || rows[r].actions < 1 ||
            rows[r].entities > scene_len || rows[r].actions > action_len ||
            rows[r].payload == nullptr) {
            return kCompactErrBounds;
        }
    }
    /* Clear every target row (including padding and dummy tail rows). */
    for (int32_t r = 0; r < padded_rows; ++r) {
        const size_t si = static_cast<size_t>(r) * S;
        const size_t ai = static_cast<size_t>(r) * A;
        std::memset(dst.entity_kind + si, 0, S * sizeof(int64_t));
        std::memset(dst.entity_def + si, 0, S * sizeof(int64_t));
        std::memset(dst.entity_aux_def + si, 0, S * sizeof(int64_t));
        std::memset(dst.entity_zone + si, 0, S * sizeof(int64_t));
        std::memset(dst.entity_flags + si, 0, S * sizeof(int64_t));
        std::memset(dst.entity_nums + si * RL6_ENTITY_NUM_DIM, 0,
                    S * RL6_ENTITY_NUM_DIM * sizeof(float));
        std::memset(dst.entity_num_mask + si * RL6_ENTITY_NUM_DIM, 0,
                    S * RL6_ENTITY_NUM_DIM * sizeof(int8_t));
        std::memset(dst.scene_valid + si, 0, S * sizeof(uint8_t));
        std::memset(dst.entity_pos + si, 0, S * sizeof(int64_t));
        std::memset(dst.pos_mask + si, 0, S * sizeof(uint8_t));
        std::memset(dst.global_nums + static_cast<size_t>(r) * RL6_GLOBAL_NUM_DIM,
                    0, RL6_GLOBAL_NUM_DIM * sizeof(float));
        std::memset(dst.global_mask + static_cast<size_t>(r) * RL6_GLOBAL_NUM_DIM,
                    0, RL6_GLOBAL_NUM_DIM * sizeof(int8_t));
        std::memset(dst.action_kind + ai, 0, A * sizeof(int64_t));
        for (size_t j = 0; j < A; ++j) {
            dst.action_src_idx[ai + j] = -1;
            dst.action_dst_idx[ai + j] = -1;
        }
        std::memset(dst.action_nums + ai * RL6_ACTION_NUM_DIM, 0,
                    A * RL6_ACTION_NUM_DIM * sizeof(float));
        std::memset(dst.action_num_mask + ai * RL6_ACTION_NUM_DIM, 0,
                    A * RL6_ACTION_NUM_DIM * sizeof(int8_t));
        std::memset(dst.action_valid + ai, 0, A * sizeof(uint8_t));
        dst.floor[r] = 0;
        dst.bosses_cleared[r] = 0;
        dst.ascension[r] = 0;
        dst.step_fraction[r] = 0.0f;
    }
    for (int32_t r = 0; r < valid_rows; ++r) {
        const CompactRowView &v = rows[r];
        const uint8_t *payload = v.payload;
        const Rl6CompactLayout &L = v.layout;
        const size_t si = static_cast<size_t>(r) * S;
        const size_t ai = static_cast<size_t>(r) * A;
        const size_t e = v.entities;
        const size_t a = v.actions;
        for (size_t i = 0; i < e; ++i) {
            dst.entity_kind[si + i] =
                static_cast<int64_t>(rd_u16(payload + L.off_entity_kind + i * 2));
            dst.entity_def[si + i] =
                static_cast<int64_t>(rd_u32(payload + L.off_entity_def + i * 4));
            dst.entity_aux_def[si + i] =
                static_cast<int64_t>(rd_u32(payload + L.off_entity_aux_def + i * 4));
            dst.entity_zone[si + i] =
                static_cast<int64_t>(rd_u16(payload + L.off_entity_zone + i * 2));
            dst.entity_flags[si + i] =
                static_cast<int64_t>(rd_u32(payload + L.off_entity_flags + i * 4));
            dst.entity_pos[si + i] =
                static_cast<int64_t>(rd_i32(payload + L.off_entity_pos + i * 4));
            dst.pos_mask[si + i] = payload[L.off_pos_mask + i];
            dst.scene_valid[si + i] = payload[L.off_scene_valid + i];
        }
        std::memcpy(dst.entity_nums + si * RL6_ENTITY_NUM_DIM,
                    payload + L.off_entity_nums,
                    e * RL6_ENTITY_NUM_DIM * sizeof(float));
        std::memcpy(dst.entity_num_mask + si * RL6_ENTITY_NUM_DIM,
                    payload + L.off_entity_num_mask,
                    e * RL6_ENTITY_NUM_DIM * sizeof(int8_t));
        std::memcpy(dst.global_nums + static_cast<size_t>(r) * RL6_GLOBAL_NUM_DIM,
                    payload + L.off_global_nums,
                    RL6_GLOBAL_NUM_DIM * sizeof(float));
        std::memcpy(dst.global_mask + static_cast<size_t>(r) * RL6_GLOBAL_NUM_DIM,
                    payload + L.off_global_mask,
                    RL6_GLOBAL_NUM_DIM * sizeof(int8_t));
        for (size_t i = 0; i < a; ++i) {
            dst.action_kind[ai + i] =
                static_cast<int64_t>(rd_u16(payload + L.off_action_kind + i * 2));
            dst.action_src_idx[ai + i] =
                static_cast<int64_t>(rd_i32(payload + L.off_action_src + i * 4));
            dst.action_dst_idx[ai + i] =
                static_cast<int64_t>(rd_i32(payload + L.off_action_dst + i * 4));
            dst.action_valid[ai + i] = payload[L.off_action_valid + i];
        }
        std::memcpy(dst.action_nums + ai * RL6_ACTION_NUM_DIM,
                    payload + L.off_action_nums,
                    a * RL6_ACTION_NUM_DIM * sizeof(float));
        std::memcpy(dst.action_num_mask + ai * RL6_ACTION_NUM_DIM,
                    payload + L.off_action_num_mask,
                    a * RL6_ACTION_NUM_DIM * sizeof(int8_t));
        dst.floor[r] = v.meta.floor;
        dst.bosses_cleared[r] = v.meta.bosses_cleared;
        dst.ascension[r] = v.meta.ascension;
        dst.step_fraction[r] = v.meta.step_fraction;
    }
    /* Dummy tail rows are valid rows: scene_valid[0]=1, action_valid[0]=1,
     * action_src/dst=-1, ascension=0; everything else is zero. */
    for (int32_t r = valid_rows; r < padded_rows; ++r) {
        const size_t si = static_cast<size_t>(r) * S;
        const size_t ai = static_cast<size_t>(r) * A;
        dst.scene_valid[si] = 1;
        dst.action_valid[ai] = 1;
    }
    return kCompactOk;
}

} /* namespace rl6 */
