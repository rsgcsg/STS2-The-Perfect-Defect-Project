#include "batch_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <limits>

namespace rl6 {

namespace {

struct CanonicalShape {
    int32_t scene;
    int32_t action;
    bool hot;
    bool cold_group;
};

std::vector<CanonicalShape> canonical_shapes(bool action_bucket_8) {
    if (action_bucket_8) {
        return {
            {31, 8, true, false},
            {48, 8, true, false},
            {96, 8, false, true},
            {31, 16, false, true},
            {48, 16, false, true},
            {96, 16, false, true},
            {96, 32, false, false},
            {128, 32, false, false},
        };
    }
    return {
        {31, 16, true, false},
        {48, 16, true, false},
        {96, 16, false, true},
        {96, 32, false, false},
        {128, 32, false, false},
    };
}

std::vector<int32_t> tier_list(const CanonicalShape &shape, bool action_bucket_8) {
    /* Exact 1:1 parity with python/stpd/p1/rl6_graph_policy.py
     * R20_NATIVE_SHAPE_ROW_TIERS and R20_NATIVE_A16_SHAPE_ROW_TIERS. */
    if (action_bucket_8) {
        if (shape.scene == 31 && shape.action == 8) {
            return {16, 32, 64, 96, 128, 160, 192, 256};
        }
        if (shape.scene == 48 && shape.action == 8) {
            return {16, 32, 64, 96, 128, 192, 256};
        }
        if (shape.scene == 96 && shape.action == 8) {
            return {16, 32, 64, 96, 128};
        }
        if ((shape.scene == 31 || shape.scene == 48) && shape.action == 16) {
            return {16, 32, 64, 128};
        }
        if (shape.scene == 96 && shape.action == 16) {
            return {16, 32, 64};
        }
        if (shape.scene == 96 && shape.action == 32) {
            return {16, 32};
        }
        if (shape.scene == 128 && shape.action == 32) {
            return {16};
        }
    } else {
        if (shape.scene == 31 && shape.action == 16) {
            return {16, 32, 64, 96, 128, 160, 192, 256};
        }
        if (shape.scene == 48 && shape.action == 16) {
            return {16, 32, 64, 96, 128, 192, 256};
        }
        if (shape.scene == 96 && shape.action == 16) {
            return {16, 32, 64, 96, 128};
        }
        if (shape.scene == 96 && shape.action == 32) {
            return {16, 32};
        }
        if (shape.scene == 128 && shape.action == 32) {
            return {16};
        }
    }
    return {16, 32};
}

int32_t scene_bucket_for(int32_t e) {
    if (e <= 31) return 31;
    if (e <= 48) return 48;
    if (e <= 96) return 96;
    if (e <= 128) return 128;
    if (e <= 192) return 192;
    if (e <= 256) return 256;
    return e;
}

int32_t action_bucket_for(int32_t a, bool action8) {
    if (action8) {
        if (a <= 8) return 8;
        if (a <= 16) return 16;
        if (a <= 32) return 32;
        if (a <= 64) return 64;
        return a;
    }
    if (a <= 16) return 16;
    if (a <= 32) return 32;
    if (a <= 64) return 64;
    return a;
}

std::vector<int32_t> filter_tiers(const std::vector<int32_t> &base,
                                  int32_t max_batch_rows,
                                  int32_t max_rows) {
    int32_t limit = max_batch_rows > 0 ? max_batch_rows : 256;
    if (max_rows > 0 && max_rows < limit) {
        limit = max_rows;
    }
    if (limit < 1) {
        limit = 1;
    }
    std::vector<int32_t> out;
    for (int32_t tier : base) {
        if (tier <= limit) {
            out.push_back(tier);
        }
    }
    if (out.empty()) {
        out.push_back(limit);
    }
    return out;
}

} /* namespace */

BatchScheduler::BatchScheduler(ShmArena *arena,
                               const Rl6DenseBatchPtrs *slots,
                               int32_t num_slots,
                               const SchedulerConfig &config)
    : arena_(arena),
      slots_(slots),
      num_slots_(num_slots > 0 ? num_slots : 1),
      config_(config) {
    if (config_.max_batch_rows <= 0) {
        config_.max_batch_rows = 256;
    }
    if (config_.max_rows > 0) {
        config_.max_batch_rows = std::min(config_.max_batch_rows, config_.max_rows);
    }
    if (config_.hot_target_rows <= 0) {
        config_.hot_target_rows = 192;
    }
    if (config_.hot_max_wait_ms < 0.0) {
        config_.hot_max_wait_ms = 2.5;
    }
    if (config_.cold_max_wait_ms < 0.0) {
        config_.cold_max_wait_ms = 5.0;
    }
    slot_busy_.assign(static_cast<size_t>(num_slots_), 0);
    build_canonical_buckets();
}

void BatchScheduler::build_canonical_buckets() {
    const std::vector<CanonicalShape> shapes =
        canonical_shapes(config_.action_bucket_8 != 0);
    for (size_t i = 0; i < shapes.size(); ++i) {
        const CanonicalShape &shape = shapes[i];
        Bucket bucket;
        bucket.scene_len = shape.scene;
        bucket.action_len = shape.action;
        bucket.stat_index = static_cast<int32_t>(i);
        bucket.priority = static_cast<int32_t>(i);
        bucket.hot = shape.hot;
        bucket.max_wait_ms =
            shape.hot ? config_.hot_max_wait_ms : config_.cold_max_wait_ms;
        bucket.tiers = filter_tiers(
            tier_list(shape, config_.action_bucket_8 != 0),
            config_.max_batch_rows, config_.max_rows);
        if (shape.hot) {
            int32_t target = config_.hot_target_rows;
            const int32_t max_tier = bucket.tiers.back();
            if (target > max_tier) {
                target = max_tier;
            }
            if (target < 1) {
                target = 1;
            }
            bucket.target_rows = target;
        } else {
            bucket.target_rows = bucket.tiers.back();
        }
        buckets_.push_back(std::move(bucket));
    }
    canonical_count_ = static_cast<int32_t>(buckets_.size());
}

void BatchScheduler::bucket_shape(int32_t entity_count,
                                  int32_t action_count,
                                  int32_t &scene_len,
                                  int32_t &action_len) const {
    scene_len = scene_bucket_for(entity_count);
    action_len = action_bucket_for(action_count,
                                   config_.action_bucket_8 != 0);
}

int32_t BatchScheduler::add_row(const SchedulerRow &row) {
    if (row.entity_count < 1 || row.action_count < 1) {
        return -1;
    }
    if (config_.max_scene > 0 && row.entity_count > config_.max_scene) {
        return -2;
    }
    if (config_.max_action > 0 && row.action_count > config_.max_action) {
        return -2;
    }
    const bool action8 = config_.action_bucket_8 != 0;
    const int32_t scene = scene_bucket_for(static_cast<int32_t>(row.entity_count));
    const int32_t action = action_bucket_for(
        static_cast<int32_t>(row.action_count), action8);
    if ((config_.max_scene > 0 && scene > config_.max_scene) ||
        (config_.max_action > 0 && action > config_.max_action)) {
        return -2;
    }

    std::lock_guard<std::mutex> lock(mu_);
    int32_t chosen = -1;
    /* Exact canonical match. */
    for (size_t i = 0; i < static_cast<size_t>(canonical_count_); ++i) {
        if (buckets_[i].scene_len == scene &&
            buckets_[i].action_len == action) {
            chosen = static_cast<int32_t>(i);
            break;
        }
    }
    if (chosen < 0 && row.action_count <= 32 &&
        row.entity_count <= 128) {
        /* Smallest canonical bucket that covers this rare shape. */
        int32_t best_scene = 0;
        int32_t best_action = 0;
        for (size_t i = 0; i < static_cast<size_t>(canonical_count_); ++i) {
            const Bucket &b = buckets_[i];
            if ((config_.max_scene > 0 && b.scene_len > config_.max_scene) ||
                (config_.max_action > 0 && b.action_len > config_.max_action) ||
                b.scene_len < row.entity_count ||
                b.action_len < row.action_count) {
                continue;
            }
            if (chosen < 0 || b.scene_len < best_scene ||
                (b.scene_len == best_scene && b.action_len < best_action)) {
                chosen = static_cast<int32_t>(i);
                best_scene = b.scene_len;
                best_action = b.action_len;
            }
        }
    }
    if (chosen < 0) {
        /* Dynamic overflow bucket keyed by the exact padded shape. */
        for (size_t i = 0; i < buckets_.size(); ++i) {
            if (buckets_[i].scene_len == scene &&
                buckets_[i].action_len == action) {
                chosen = static_cast<int32_t>(i);
                break;
            }
        }
        if (chosen < 0) {
            Bucket bucket;
            bucket.scene_len = scene;
            bucket.action_len = action;
            // Legal shapes are bounded by the configured dense slots. The
            // fixed ABI counters aggregate the long tail in their last bin.
            bucket.priority = static_cast<int32_t>(buckets_.size());
            bucket.stat_index = std::min(bucket.priority,
                                         static_cast<int32_t>(RL6_MAX_BUCKETS) - 1);
            bucket.hot = false;
            bucket.max_wait_ms = config_.cold_max_wait_ms;
            CanonicalShape shape{scene, action, false, true};
            bucket.tiers = filter_tiers(
                tier_list(shape, config_.action_bucket_8 != 0),
                config_.max_batch_rows, config_.max_rows);
            // Flat slots hold 256 columns per configured row (or one
            // complete decision). Bound padded attention work as well.
            const int64_t width = std::max(scene, action);
            if (width > 256) {
                const int64_t flat = int64_t(config_.max_batch_rows) * 256 / width;
                const int64_t attention = 2048LL * 2048 / (width * width);
                const int32_t limit = static_cast<int32_t>(
                    std::max<int64_t>(1, std::min(flat, attention)));
                bucket.tiers = filter_tiers(bucket.tiers, limit, config_.max_rows);
            }
            bucket.target_rows = bucket.tiers.back();
            // Recycle idle exact shapes. Dispatch owns its rows and dimensions
            // before releasing the lock. Keep the named statistics bins stable.
            for (size_t i = RL6_MAX_BUCKETS; i < buckets_.size(); ++i) {
                if (buckets_[i].rows.empty()) {
                    bucket.priority = static_cast<int32_t>(i);
                    chosen = bucket.priority;
                    buckets_[i] = std::move(bucket);
                    break;
                }
            }
            if (chosen < 0) {
                buckets_.push_back(std::move(bucket));
                chosen = static_cast<int32_t>(buckets_.size() - 1);
            }
        }
    }
    if (chosen < 0 || chosen >= static_cast<int32_t>(buckets_.size())) {
        return -1;
    }
    Bucket &target_bucket = buckets_[static_cast<size_t>(chosen)];
    target_bucket.rows.push_back(row);
    const size_t new_size = target_bucket.rows.size();
    stats_.bucket_count = static_cast<int32_t>(buckets_.size());
    if (drain_ || new_size == 1 ||
        static_cast<int32_t>(new_size) == target_bucket.target_rows ||
        (static_cast<int32_t>(new_size) > target_bucket.target_rows &&
         static_cast<int32_t>(new_size) == target_bucket.tiers.back())) {
        cv_.notify_one();
    }
    return 0;
}

int32_t BatchScheduler::poll_ready_batch(
    int32_t timeout_ms,
    Rl6ReadyBatch &out_batch,
    std::vector<SchedulerRow> &out_rows,
    uint64_t *out_dispatch_ns) {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point start = Clock::now();
    const Clock::time_point deadline =
        timeout_ms < 0 ? Clock::time_point::max()
                       : start + std::chrono::milliseconds(timeout_ms);
    std::unique_lock<std::mutex> lock(mu_);
    while (true) {
        if (stopping_) {
            return -2;
        }
        int32_t slot = -1;
        for (int32_t i = 0; i < num_slots_; ++i) {
            if (!slot_busy_[static_cast<size_t>(i)]) {
                slot = i;
                break;
            }
        }
        const uint64_t now = monotonic_ns();
        int32_t ready_bucket = -1;
        int32_t best_tier = -1; /* 2=overdue (>=2x wait), 1=target_reached, 0=deadline */
        uint64_t best_overdue_age = 0;
        int32_t best_priority = 0;
        int64_t next_wake_ns = -1;
        for (size_t i = 0; i < buckets_.size(); ++i) {
            const Bucket &bucket = buckets_[i];
            if (bucket.rows.empty()) {
                continue;
            }
            const uint64_t oldest_ns = bucket.rows.front().enqueue_ns;
            const uint64_t age = now >= oldest_ns ? now - oldest_ns : 0;
            const uint64_t max_wait_ns = static_cast<uint64_t>(
                bucket.max_wait_ms * 1000000.0);
            const bool target_reached =
                static_cast<int32_t>(bucket.rows.size()) >= bucket.target_rows;
            const bool deadline_reached =
                drain_ || max_wait_ns == 0 || age >= max_wait_ns;
            if (target_reached || deadline_reached) {
                const bool overdue =
                    !drain_ && max_wait_ns > 0 && age >= max_wait_ns * 2ULL;
                const int32_t tier = overdue ? 2 : (target_reached ? 1 : 0);
                bool better = (ready_bucket < 0 || tier > best_tier);
                if (!better && tier == best_tier) {
                    if (tier == 2) {
                        better = (age > best_overdue_age ||
                                  (age == best_overdue_age &&
                                   bucket.priority < best_priority));
                    } else {
                        better = (bucket.priority < best_priority);
                    }
                }
                if (better) {
                    ready_bucket = static_cast<int32_t>(i);
                    best_tier = tier;
                    best_overdue_age = age;
                    best_priority = bucket.priority;
                }
            } else {
                const uint64_t wait_ns =
                    max_wait_ns > age ? max_wait_ns - age : 0;
                if (next_wake_ns < 0 ||
                    static_cast<int64_t>(wait_ns) < next_wake_ns) {
                    next_wake_ns = static_cast<int64_t>(wait_ns);
                }
            }
        }
        if (ready_bucket >= 0 && slot >= 0) {
            Bucket &bucket = buckets_[static_cast<size_t>(ready_bucket)];
            const int32_t max_tier = bucket.tiers.back();
            int32_t valid_rows = static_cast<int32_t>(bucket.rows.size());
            if (valid_rows > max_tier) {
                valid_rows = max_tier;
            }
            int32_t padded_rows = max_tier;
            for (int32_t tier : bucket.tiers) {
                if (tier >= valid_rows) {
                    padded_rows = tier;
                    break;
                }
            }
            const int32_t scene_len = bucket.scene_len;
            const int32_t action_len = bucket.action_len;
            const int32_t stat_index = bucket.stat_index;
            const Rl6DenseBatchPtrs slot_ptrs = slots_[slot];
            slot_busy_[static_cast<size_t>(slot)] = 1;
            out_rows.clear();
            out_rows.reserve(static_cast<size_t>(valid_rows));
            for (int32_t r = 0; r < valid_rows; ++r) {
                out_rows.push_back(bucket.rows.front());
                bucket.rows.pop_front();
            }
            stats_.batches_dispatched += 1;
            stats_.total_valid_rows += static_cast<uint64_t>(valid_rows);
            stats_.total_padded_rows += static_cast<uint64_t>(padded_rows);
            if (stat_index >= 0 &&
                stat_index < static_cast<int32_t>(RL6_MAX_BUCKETS)) {
                stats_.bucket_batch_counts[stat_index] += 1;
                stats_.bucket_row_counts[stat_index] +=
                    static_cast<uint64_t>(valid_rows);
            }
            stats_.bucket_count = static_cast<int32_t>(buckets_.size());
            const uint64_t batch_id = ++next_batch_id_;
            const uint64_t policy_ver =
                arena_ != nullptr ? arena_->policy_version() : 0;
            /* Unlock before compact row gather so decode/IO threads never stall. */
            lock.unlock();

            thread_local std::vector<CompactRowView> views;
            views.resize(static_cast<size_t>(valid_rows));
            bool ok = true;
            for (int32_t r = 0; r < valid_rows && ok; ++r) {
                const SchedulerRow &row = out_rows[static_cast<size_t>(r)];
                const uint8_t *data =
                    (row.row_bytes && row.row_bytes->size() >= row.total_row_bytes)
                        ? row.row_bytes->data()
                        : nullptr;
                if (data == nullptr ||
                    !compact_row_view(data, row.total_row_bytes,
                                      views[static_cast<size_t>(r)])) {
                    ok = false;
                }
            }
            if (!ok) {
                release_slot(slot);
                return -1;
            }
            const uint64_t gather_start = monotonic_ns();
            const int32_t gather_status = gather_compact_rows(
                views.data(), valid_rows, padded_rows,
                scene_len, action_len, slot_ptrs);
            const uint64_t gather_end = monotonic_ns();
            if (gather_status != kCompactOk) {
                release_slot(slot);
                return -1;
            }
            const uint64_t dispatch_ns = gather_end;
            uint64_t batch_queue_wait_us = 0;
            for (int32_t r = 0; r < valid_rows; ++r) {
                const SchedulerRow &row = out_rows[static_cast<size_t>(r)];
                const uint64_t age = dispatch_ns >= row.enqueue_ns
                                         ? dispatch_ns - row.enqueue_ns
                                         : 0;
                batch_queue_wait_us += age / 1000ULL;
            }
            sum_queue_wait_us_.fetch_add(batch_queue_wait_us,
                                         std::memory_order_relaxed);
            sum_gather_us_.fetch_add((gather_end - gather_start) / 1000ULL,
                                     std::memory_order_relaxed);
            out_batch.batch_id = batch_id;
            out_batch.slot_index = slot;
            out_batch.scene_len = scene_len;
            out_batch.action_len = action_len;
            out_batch.padded_rows = padded_rows;
            out_batch.valid_rows = valid_rows;
            out_batch.policy_version = policy_ver;
            if (out_dispatch_ns != nullptr) {
                *out_dispatch_ns = dispatch_ns;
            }
            return 1;
        }
        if (timeout_ms == 0) {
            return 0;
        }
        const Clock::time_point now_clock = Clock::now();
        if (timeout_ms > 0 && now_clock >= deadline) {
            return 0;
        }
        Clock::time_point wake = deadline;
        if (next_wake_ns >= 0) {
            const Clock::time_point row_wake =
                now_clock + std::chrono::nanoseconds(next_wake_ns);
            if (row_wake < wake) {
                wake = row_wake;
            }
        } else if (ready_bucket >= 0 && slot < 0) {
            /* Rows are ready, waiting only for a staging slot. */
            wake = deadline;
        }
        if (timeout_ms < 0 && next_wake_ns < 0 &&
            !(ready_bucket >= 0 && slot < 0)) {
            cv_.wait(lock);
        } else {
            cv_.wait_until(lock, wake);
        }
    }
}

void BatchScheduler::release_slot(int32_t slot_index) {
    if (slot_index < 0 || slot_index >= num_slots_) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    slot_busy_[static_cast<size_t>(slot_index)] = 0;
    cv_.notify_all();
}

void BatchScheduler::set_drain(bool value) {
    std::lock_guard<std::mutex> lock(mu_);
    drain_ = value;
    cv_.notify_all();
}

void BatchScheduler::set_stopping(bool value) {
    std::lock_guard<std::mutex> lock(mu_);
    stopping_ = value;
    cv_.notify_all();
}

void BatchScheduler::notify_all() {
    std::lock_guard<std::mutex> lock(mu_);
    cv_.notify_all();
}

uint64_t BatchScheduler::pending_rows() const {
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t total = 0;
    for (const Bucket &bucket : buckets_) {
        total += bucket.rows.size();
    }
    return total;
}

SchedulerStats BatchScheduler::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    SchedulerStats copy = stats_;
    copy.sum_queue_wait_us =
        sum_queue_wait_us_.load(std::memory_order_relaxed);
    copy.sum_gather_us = sum_gather_us_.load(std::memory_order_relaxed);
    return copy;
}

void BatchScheduler::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    for (Bucket &bucket : buckets_) {
        bucket.rows.clear();
    }
}

} /* namespace rl6 */
