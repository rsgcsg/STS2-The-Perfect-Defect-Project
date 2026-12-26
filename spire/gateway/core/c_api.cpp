#include "c_api.h"

#include <cstring>
#include <string>
#include <vector>

#include "gateway.hpp"
#include "p1v3_compact.hpp"
#include "scorer.hpp"
#include "shm_arena.hpp"

namespace {

void write_error(char *err_buf, size_t err_cap, const std::string &message) {
    if (err_buf == nullptr || err_cap == 0) {
        return;
    }
    const size_t copy = message.size() < err_cap - 1 ? message.size()
                                                     : err_cap - 1;
    if (copy > 0) {
        std::memcpy(err_buf, message.data(), copy);
    }
    err_buf[copy] = '\0';
}

rl6::Gateway *as_gateway(void *handle) {
    return static_cast<rl6::Gateway *>(handle);
}

} /* namespace */

extern "C" uint32_t rl6_native_abi_version(void) {
    return RL6_NATIVE_ABI_VERSION;
}

extern "C" void *rl6_gateway_create(const Rl6GatewayConfig *cfg,
                                    int32_t num_staging_slots,
                                    const Rl6DenseBatchPtrs *slots,
                                    int32_t max_rows,
                                    int32_t max_scene,
                                    int32_t max_action,
                                    char *err_buf,
                                    size_t err_cap) {
    if (cfg == nullptr) {
        write_error(err_buf, err_cap, "rl6_gateway_config_required");
        return nullptr;
    }
    std::string error;
    std::unique_ptr<rl6::Gateway> gateway = rl6::Gateway::create(
        *cfg, num_staging_slots, slots, max_rows, max_scene, max_action,
        error);
    if (!gateway) {
        write_error(err_buf, err_cap,
                    error.empty() ? "rl6_gateway_create_failed" : error);
        return nullptr;
    }
    return gateway.release();
}

extern "C" int32_t rl6_gateway_start(void *handle) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr) {
        return -1;
    }
    return gateway->start();
}

extern "C" int32_t rl6_gateway_bound_port(void *handle) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr) {
        return -1;
    }
    return gateway->bound_port();
}

extern "C" int32_t rl6_gateway_set_policy_version(void *handle,
                                                  uint64_t version) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr) {
        return -1;
    }
    gateway->set_policy_version(version);
    return 0;
}

extern "C" int32_t rl6_gateway_poll_batch(void *handle,
                                          int32_t timeout_ms,
                                          Rl6ReadyBatch *out_batch) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr || out_batch == nullptr) {
        return -1;
    }
    std::memset(out_batch, 0, sizeof(Rl6ReadyBatch));
    return gateway->poll_batch(timeout_ms, *out_batch);
}

extern "C" int32_t rl6_gateway_complete_batch(void *handle,
                                              uint64_t batch_id,
                                              const float *scores,
                                              const float *outcome_logits,
                                              const float *hp,
                                              int32_t action_stride) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr) {
        return -1;
    }
    return gateway->complete_batch(batch_id, scores, outcome_logits, hp,
                                   action_stride);
}

extern "C" int32_t rl6_gateway_fail_batch(void *handle,
                                          uint64_t batch_id,
                                          const char *reason) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr) {
        return -1;
    }
    return gateway->fail_batch(batch_id, reason);
}

extern "C" int32_t rl6_gateway_get_stats(void *handle,
                                         Rl6GatewayStats *out_stats) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr || out_stats == nullptr) {
        return -1;
    }
    std::memset(out_stats, 0, sizeof(Rl6GatewayStats));
    gateway->get_stats(*out_stats);
    return 0;
}

extern "C" int32_t rl6_gateway_drain_and_stop(void *handle,
                                              int32_t drain_timeout_ms) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr) {
        return -1;
    }
    return gateway->drain_and_stop(drain_timeout_ms);
}

extern "C" void rl6_gateway_destroy(void *handle) {
    rl6::Gateway *gateway = as_gateway(handle);
    if (gateway == nullptr) {
        return;
    }
    (void)gateway->drain_and_stop(0);
    delete gateway;
}

extern "C" int32_t rl6_native_decode_one_compact(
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
    Rl6NativeDecodeResult *out_result) {
    if (out_result != nullptr) {
        std::memset(out_result, 0, sizeof(Rl6NativeDecodeResult));
    }
    rl6::CompactDecodeParams params;
    params.schema_hash_u64 = schema_hash_u64;
    params.expected_vocab_version = expected_vocab_version;
    params.have_vocab = (vocab_namespace_sizes != nullptr && vocab_field_count > 0) ? 1 : 0;
    params.namespace_sizes = vocab_namespace_sizes;
    params.field_paths = vocab_field_paths;
    params.field_path_count = vocab_field_count;
    params.verify_crc = verify_crc != 0 ? 1 : 0;
    params.verify_digests = verify_digests != 0 ? 1 : 0;
    rl6::CompactDecodeOutcome outcome;
    const int32_t status = rl6::decode_one_compact_to_buffer(
        frame, frame_len, params, row_out, row_capacity, outcome);
    if (out_result != nullptr) {
        out_result->status = outcome.status;
        out_result->p1v3_error = outcome.p1v3_error;
        out_result->error_row = outcome.error_row;
        out_result->total_row_bytes = outcome.total_row_bytes;
        out_result->entities = outcome.entities;
        out_result->actions = outcome.actions;
    }
    return status;
}

extern "C" int32_t rl6_native_gather_dense(
    const uint8_t *const *row_ptrs,
    const uint32_t *row_total_bytes,
    int32_t valid_rows,
    int32_t padded_rows,
    int32_t scene_len,
    int32_t action_len,
    const Rl6DenseBatchPtrs *dst) {
    if (dst == nullptr || valid_rows < 0 || padded_rows < valid_rows) {
        return rl6::kCompactErrInvalid;
    }
    if (valid_rows > 0 && row_ptrs == nullptr) {
        return rl6::kCompactErrInvalid;
    }
    std::vector<rl6::CompactRowView> views(static_cast<size_t>(valid_rows));
    for (int32_t i = 0; i < valid_rows; ++i) {
        const uint8_t *bytes = row_ptrs[i];
        if (bytes == nullptr) {
            return rl6::kCompactErrInvalid;
        }
        size_t total = row_total_bytes != nullptr
                           ? static_cast<size_t>(row_total_bytes[i])
                           : 0;
        if (total == 0) {
            Rl6RowMeta meta;
            std::memcpy(&meta, bytes, sizeof(Rl6RowMeta));
            if (meta.entity_count < 1 || meta.action_count < 1) {
                return rl6::kCompactErrInvalid;
            }
            total = rl6_compact_layout(meta.entity_count,
                                       meta.action_count).total_row_bytes;
        }
        if (!rl6::compact_row_view(bytes, total, views[static_cast<size_t>(i)])) {
            return rl6::kCompactErrInvalid;
        }
    }
    return rl6::gather_compact_rows(views.data(), valid_rows, padded_rows,
                                    scene_len, action_len, *dst);
}

extern "C" int32_t rl6_native_score_batch_ref(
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
    Rl6NativeScoreRow *out_rows) {
    if (rows < 0 || action_len <= 0 || out_rows == nullptr ||
        scores == nullptr || outcome_logits == nullptr || hp == nullptr ||
        action_valid == nullptr) {
        return -1;
    }
    const int32_t stride = action_stride > 0 ? action_stride : action_len;
    if (stride < action_len) {
        return -1;
    }
    rl6::Scorer scorer(sampling_seed, temperature, reward_table_11x53);
    for (int32_t r = 0; r < rows; ++r) {
        rl6::ScoreRowRequest request;
        request.scores = scores + static_cast<size_t>(r) * stride;
        request.outcome_logits =
            outcome_logits + static_cast<size_t>(r) * RL6_OUTCOME_CLASSES;
        request.score_stride = stride;
        request.action_len = action_len;
        request.action_valid =
            action_valid + static_cast<size_t>(r) * action_len;
        request.valid_len = action_len;
        request.hp = hp[r];
        request.ascension = ascension != nullptr ? ascension[r] : 0;
        request.arm = arm != nullptr ? arm[r] : 0;
        request.receipt_id =
            receipt_ids != nullptr ? receipt_ids[r]
                                   : static_cast<uint64_t>(r + 1);
        request.policy_version = policy_version;
        uint32_t catalog = 0;
        for (int32_t j = 0; j < action_len; ++j) {
            if (request.action_valid[j] != 0) {
                ++catalog;
            }
        }
        request.catalog_len = static_cast<uint16_t>(catalog);
        rl6::ScoreRowResult result;
        scorer.score(request, result);
        Rl6NativeScoreRow &out = out_rows[r];
        std::memset(&out, 0, sizeof(out));
        out.error_code = static_cast<uint8_t>(result.status);
        out.action_index = result.action_index;
        out.catalog_len = request.catalog_len;
        out.arm = request.arm;
        out.ascension = request.ascension;
        out.old_logp = result.old_logp;
        out.value = result.value;
        out.hp = result.hp;
        std::memcpy(out.outcome_probs, result.outcome_probs,
                    RL6_OUTCOME_CLASSES * sizeof(float));
    }
    return 0;
}

extern "C" int32_t rl6_native_greedy_connection(uint64_t connection_id,
                                                double fraction) {
    return rl6::greedy_connection(connection_id, fraction) ? 1 : 0;
}

extern "C" uint32_t rl6_native_chunk_crc(
    const Rl6ChunkDescriptor *descriptor) {
    if (descriptor == nullptr) {
        return 0;
    }
    return rl6::chunk_descriptor_crc(*descriptor);
}
