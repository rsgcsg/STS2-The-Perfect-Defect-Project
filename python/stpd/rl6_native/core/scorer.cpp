#include "scorer.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace rl6 {

namespace {

void default_reward_table(double out[11][RL6_OUTCOME_CLASSES]) {
    std::memset(out, 0, sizeof(double) * 11 * RL6_OUTCOME_CLASSES);
    static const int kBossFloors[3] = {17, 33, 48};
    for (int ascension = 0; ascension < 11; ++ascension) {
        const double finish = ascension == 10 ? 49.0 : 48.0;
        for (int cls = 0; cls < 49; ++cls) {
            const int floor = cls;
            int bosses = 0;
            for (int boss = 0; boss < 3; ++boss) {
                if (kBossFloors[boss] < floor) {
                    ++bosses;
                }
            }
            double progress = static_cast<double>(floor) / finish;
            if (progress > 1.0) {
                progress = 1.0;
            }
            out[ascension][cls] =
                0.5 * progress * progress + 0.1 * static_cast<double>(bosses);
        }
        out[ascension][49] = 1.0;
        {
            double progress = 35.0 / finish;
            if (progress > 1.0) {
                progress = 1.0;
            }
            out[ascension][50] = 0.5 * progress * progress + 0.1;
        }
        {
            double progress = (finish < 49.0) ? 1.0 : 49.0 / finish;
            if (progress > 1.0) {
                progress = 1.0;
            }
            out[ascension][51] = 0.5 * progress * progress + 0.2;
            out[ascension][52] = 0.5 * progress * progress + 0.3;
        }
    }
}

inline bool valid_at(const ScoreRowRequest &request, int32_t index) {
    if (index < 0 || index >= request.action_len) {
        return false;
    }
    if (index >= request.valid_len || request.action_valid == nullptr) {
        return false;
    }
    return request.action_valid[index] != 0;
}

} /* namespace */

bool greedy_connection(uint64_t connection_id, double fraction) {
    if (!std::isfinite(fraction) || fraction < 0.0 || fraction > 1.0) {
        return false;
    }
    if (fraction <= 0.0 || connection_id == 0) {
        return false;
    }
    if (fraction >= 1.0) {
        return true;
    }
    const double current =
        std::ceil(static_cast<double>(connection_id) * fraction);
    const double previous =
        std::ceil(static_cast<double>(connection_id - 1) * fraction);
    return current > previous;
}

Scorer::Scorer(uint64_t sampling_seed,
               double temperature,
               const float *reward_table_11x53)
    : seed_(sampling_seed),
      temperature_(temperature > 0.0 && std::isfinite(temperature)
                       ? temperature
                       : 1.0) {
    if (reward_table_11x53 != nullptr) {
        for (int ascension = 0; ascension < 11; ++ascension) {
            for (int cls = 0; cls < static_cast<int>(RL6_OUTCOME_CLASSES); ++cls) {
                reward_table_[ascension][cls] = static_cast<double>(
                    reward_table_11x53[ascension * RL6_OUTCOME_CLASSES + cls]);
            }
        }
    } else {
        default_reward_table(reward_table_);
    }
}

double Scorer::uniform(uint64_t policy_version, uint64_t receipt_id) const {
    const uint64_t base = seed_ + policy_version * kSplitMixGolden;
    const uint64_t state = base + receipt_id * kSplitMixReceipt;
    uint64_t z = state + kSplitMixGolden;
    z = (z ^ (z >> 30)) * kSplitMixMix1;
    z = (z ^ (z >> 27)) * kSplitMixMix2;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

double Scorer::expected_value(int ascension,
                              const float probs[RL6_OUTCOME_CLASSES]) const {
    if (ascension < 0 || ascension > 10) {
        return 0.0;
    }
    double value = 0.0;
    for (int i = 0; i < static_cast<int>(RL6_OUTCOME_CLASSES); ++i) {
        value += static_cast<double>(probs[i]) *
                 reward_table_[ascension][i];
    }
    return value;
}

void Scorer::score(const ScoreRowRequest &request,
                   ScoreRowResult &out) const {
    out = ScoreRowResult{};
    const int32_t action_len = request.action_len;
    if (request.scores == nullptr || action_len <= 0 ||
        request.score_stride < action_len) {
        out.status = 1;
        return;
    }
    thread_local std::vector<float> logits;
    thread_local std::vector<float> shifted;
    thread_local std::vector<float> logp;
    thread_local std::vector<float> exp_probs;
    logits.resize(static_cast<size_t>(action_len));
    shifted.resize(static_cast<size_t>(action_len));
    logp.resize(static_cast<size_t>(action_len));
    exp_probs.resize(static_cast<size_t>(action_len));

    const float temperature = static_cast<float>(temperature_);
    for (int32_t j = 0; j < action_len; ++j) {
        logits[static_cast<size_t>(j)] =
            request.scores[static_cast<size_t>(j)] / temperature;
    }
    float row_max = logits[0];
    for (int32_t j = 1; j < action_len; ++j) {
        const float value = logits[static_cast<size_t>(j)];
        if (std::isnan(value)) {
            row_max = value;
            break;
        }
        if (value > row_max) {
            row_max = value;
        }
    }
    double exp_sum = 0.0;
    for (int32_t j = 0; j < action_len; ++j) {
        const float s = logits[static_cast<size_t>(j)] - row_max;
        shifted[static_cast<size_t>(j)] = s;
        exp_sum += static_cast<double>(std::exp(s));
    }
    const float log_norm = std::log(static_cast<float>(exp_sum));
    for (int32_t j = 0; j < action_len; ++j) {
        logp[static_cast<size_t>(j)] =
            shifted[static_cast<size_t>(j)] - log_norm;
    }

    uint32_t action_index = 0;
    if (request.arm == RL6_ARM_GREEDY) {
        bool have = false;
        float best = 0.0f;
        for (int32_t j = 0; j < action_len; ++j) {
            if (!valid_at(request, j)) {
                continue;
            }
            const float value = logits[static_cast<size_t>(j)];
            if (!have) {
                have = true;
                best = value;
                action_index = static_cast<uint32_t>(j);
            } else if (value > best) {
                best = value;
                action_index = static_cast<uint32_t>(j);
            }
        }
        if (!have) {
            action_index = 0;
        }
    } else {
        const double draw = uniform(request.policy_version, request.receipt_id);
        const float u = static_cast<float>(draw);
        float cumulative = 0.0f;
        int32_t count = 0;
        for (int32_t j = 0; j < action_len; ++j) {
            exp_probs[static_cast<size_t>(j)] =
                std::exp(logp[static_cast<size_t>(j)]);
            cumulative = cumulative + exp_probs[static_cast<size_t>(j)];
            if (cumulative < u) {
                ++count;
            }
        }
        int32_t sampled = count;
        if (sampled > action_len - 1) {
            sampled = action_len - 1;
        }
        if (!valid_at(request, sampled)) {
            int32_t last_legal = action_len - 1;
            for (int32_t j = action_len - 1; j >= 0; --j) {
                if (valid_at(request, j)) {
                    last_legal = j;
                    break;
                }
            }
            sampled = last_legal;
        }
        action_index = static_cast<uint32_t>(sampled);
    }
    const float selected_logp = logp[action_index];

    if (request.outcome_logits == nullptr) {
        out.status = 1;
        return;
    }
    float outcome_max = request.outcome_logits[0];
    bool outcome_nan = std::isnan(outcome_max);
    for (int32_t i = 1; i < static_cast<int32_t>(RL6_OUTCOME_CLASSES); ++i) {
        const float value = request.outcome_logits[i];
        if (std::isnan(value)) {
            outcome_nan = true;
            break;
        }
        if (value > outcome_max) {
            outcome_max = value;
        }
    }
    if (outcome_nan) {
        outcome_max = std::numeric_limits<float>::quiet_NaN();
    }
    float exp_class[RL6_OUTCOME_CLASSES];
    double total = 0.0;
    for (int32_t i = 0; i < static_cast<int32_t>(RL6_OUTCOME_CLASSES); ++i) {
        float value = std::exp(request.outcome_logits[i] - outcome_max);
        if (!std::isfinite(value)) {
            value = 0.0f;
        }
        exp_class[i] = value;
        total += static_cast<double>(value);
    }
    if (total <= 0.0) {
        for (int32_t i = 0; i < static_cast<int32_t>(RL6_OUTCOME_CLASSES); ++i) {
            exp_class[i] = 1.0f;
        }
        total = static_cast<double>(RL6_OUTCOME_CLASSES);
    }
    const float total_f = static_cast<float>(total);
    for (int32_t i = 0; i < static_cast<int32_t>(RL6_OUTCOME_CLASSES); ++i) {
        out.outcome_probs[i] = exp_class[i] / total_f;
    }
    const double value = expected_value(request.ascension, out.outcome_probs);
    out.action_index = action_index;
    out.old_logp = selected_logp;
    out.value = static_cast<float>(value);
    out.hp = request.hp;
    bool finite = std::isfinite(selected_logp) &&
                  std::isfinite(out.value) && std::isfinite(out.hp);
    if (finite) {
        for (int32_t i = 0; i < static_cast<int32_t>(RL6_OUTCOME_CLASSES); ++i) {
            if (!std::isfinite(out.outcome_probs[i])) {
                finite = false;
                break;
            }
        }
    }
    out.status = finite ? 0 : 1;
}

} /* namespace rl6 */
