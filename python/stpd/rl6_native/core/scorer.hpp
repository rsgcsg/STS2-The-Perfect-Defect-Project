#ifndef STPD_RL6_NATIVE_SCORER_HPP
#define STPD_RL6_NATIVE_SCORER_HPP

#include <cstdint>

#include "abi.h"

namespace rl6 {

constexpr uint64_t kSplitMixGolden = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kSplitMixReceipt = 0xD1B54A32D192ED03ULL;
constexpr uint64_t kSplitMixMix1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kSplitMixMix2 = 0x94D049BB133111EBULL;

/* Exact Python ``ceil(c * fraction) > ceil((c - 1) * fraction)`` Bresenham. */
bool greedy_connection(uint64_t connection_id, double fraction);

struct ScoreRowRequest {
    const float *scores = nullptr;      /* row pointer, stride = score_stride */
    const float *outcome_logits = nullptr; /* [53] */
    int32_t score_stride = 0;
    int32_t action_len = 0;             /* full dense bucket width */
    const uint8_t *action_valid = nullptr; /* actual row action_valid bytes */
    int32_t valid_len = 0;              /* number of actual actions */
    float hp = 0.0f;
    uint8_t ascension = 0;
    uint8_t arm = 0;                    /* RL6_ARM_CONTROL / RL6_ARM_GREEDY */
    uint64_t receipt_id = 0;
    uint64_t policy_version = 0;
    uint16_t catalog_len = 0;
};

struct ScoreRowResult {
    int32_t status = 0;                 /* 0 ok, 1 non_finite_output */
    uint32_t action_index = 0;
    float old_logp = 0.0f;
    float value = 0.0f;
    float hp = 0.0f;
    float outcome_probs[RL6_OUTCOME_CLASSES]{};
};

class Scorer {
public:
    Scorer(uint64_t sampling_seed,
           double temperature,
           const float *reward_table_11x53);

    double uniform(uint64_t policy_version, uint64_t receipt_id) const;
    void score(const ScoreRowRequest &request, ScoreRowResult &out) const;
    double expected_value(int ascension,
                          const float probs[RL6_OUTCOME_CLASSES]) const;

    uint64_t sampling_seed() const { return seed_; }
    double temperature() const { return temperature_; }

private:
    uint64_t seed_ = 0;
    double temperature_ = 1.0;
    double reward_table_[11][RL6_OUTCOME_CLASSES]{};
};

} /* namespace rl6 */

#endif /* STPD_RL6_NATIVE_SCORER_HPP */
