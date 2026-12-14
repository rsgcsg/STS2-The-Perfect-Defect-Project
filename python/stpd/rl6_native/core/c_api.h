#ifndef STPD_RL6_NATIVE_C_API_H
#define STPD_RL6_NATIVE_C_API_H

#include <stddef.h>
#include <stdint.h>

#include "abi.h"

#ifdef __cplusplus
extern "C" {
#endif

uint32_t rl6_native_abi_version(void);

void *rl6_gateway_create(const Rl6GatewayConfig *cfg,
                         int32_t num_staging_slots,
                         const Rl6DenseBatchPtrs *slots,
                         int32_t max_rows,
                         int32_t max_scene,
                         int32_t max_action,
                         char *err_buf,
                         size_t err_cap);
int32_t rl6_gateway_start(void *handle);
int32_t rl6_gateway_bound_port(void *handle);
int32_t rl6_gateway_set_policy_version(void *handle, uint64_t version);
int32_t rl6_gateway_poll_batch(void *handle,
                               int32_t timeout_ms,
                               Rl6ReadyBatch *out_batch);
int32_t rl6_gateway_complete_batch(void *handle,
                                   uint64_t batch_id,
                                   const float *scores,
                                   const float *outcome_logits,
                                   const float *hp,
                                   int32_t action_stride);
int32_t rl6_gateway_fail_batch(void *handle,
                               uint64_t batch_id,
                               const char *reason);
int32_t rl6_gateway_get_stats(void *handle, Rl6GatewayStats *out_stats);
int32_t rl6_gateway_drain_and_stop(void *handle, int32_t drain_timeout_ms);
void rl6_gateway_destroy(void *handle);

typedef struct Rl6NativeDecodeResult {
    int32_t status;
    int32_t p1v3_error;
    int32_t error_row;
    uint32_t total_row_bytes;
    uint16_t entities;
    uint16_t actions;
} Rl6NativeDecodeResult;

int32_t rl6_native_decode_one_compact(
    const uint8_t *frame,
    size_t frame_len,
    uint64_t schema_hash_u64,
    uint64_t expected_vocab_version,
    const int32_t *vocab_namespace_sizes,
    const char *const *vocab_field_paths,
    int32_t vocab_field_count,
    int32_t verify_crc,
    int32_t verify_digests,
    uint8_t *row_out,
    size_t row_capacity,
    Rl6NativeDecodeResult *out_result);

int32_t rl6_native_gather_dense(const uint8_t *const *row_ptrs,
                                const uint32_t *row_total_bytes,
                                int32_t valid_rows,
                                int32_t padded_rows,
                                int32_t scene_len,
                                int32_t action_len,
                                const Rl6DenseBatchPtrs *dst);

typedef struct Rl6NativeScoreRow {
    uint32_t action_index;
    uint32_t catalog_len;
    uint8_t arm;
    uint8_t ascension;
    uint8_t error_code;
    float old_logp;
    float value;
    float hp;
    float outcome_probs[RL6_OUTCOME_CLASSES];
} Rl6NativeScoreRow;

int32_t rl6_native_score_batch_ref(
    int32_t rows,
    int32_t action_len,
    int32_t action_stride,
    const float *scores,
    const float *outcome_logits,
    const float *hp,
    const uint8_t *action_valid,
    const uint8_t *ascension,
    const uint8_t *arm,
    const uint64_t *receipt_ids,
    uint64_t policy_version,
    uint64_t sampling_seed,
    double temperature,
    const float *reward_table_11x53,
    Rl6NativeScoreRow *out_rows);

int32_t rl6_native_greedy_connection(uint64_t connection_id, double fraction);
uint32_t rl6_native_chunk_crc(const Rl6ChunkDescriptor *descriptor);

#ifdef __cplusplus
}
#endif

#endif /* STPD_RL6_NATIVE_C_API_H */
