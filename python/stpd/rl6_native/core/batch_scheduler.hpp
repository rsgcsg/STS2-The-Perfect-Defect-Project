#ifndef STPD_RL6_NATIVE_BATCH_SCHEDULER_HPP
#define STPD_RL6_NATIVE_BATCH_SCHEDULER_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

#include "abi.h"
#include "p1v3_compact.hpp"
#include "shm_arena.hpp"

namespace rl6 {

struct SchedulerConfig {
    int32_t max_batch_rows = 256;
    int32_t hot_target_rows = 192;
    double hot_max_wait_ms = 2.5;
    double cold_max_wait_ms = 5.0;
    int32_t action_bucket_8 = 1;
    int32_t max_rows = 0;
    int32_t max_scene = 0;
    int32_t max_action = 0;
    int32_t num_slots = 1;
};

struct SchedulerRow {
    RowBufferPtr row_bytes;
    uint64_t receipt_id = 0;
    uint32_t total_row_bytes = 0;
    uint16_t entity_count = 0;
    uint16_t action_count = 0;
    uint64_t connection_id = 0;
    uint64_t connection_epoch = 0;
    uint64_t control_token = 0;
    uint64_t snapshot_id = 0;
    uint64_t pending_step = 0;
    uint64_t received_ns = 0;
    uint8_t arm = 0;
    uint32_t source_shard = 0;
    uint32_t prefix_crc32 = 0xFFFFFFFFU;
    uint64_t enqueue_ns = 0;
};

struct SchedulerStats {
    uint64_t batches_dispatched = 0;
    uint64_t total_valid_rows = 0;
    uint64_t total_padded_rows = 0;
    uint64_t sum_queue_wait_us = 0;
    uint64_t sum_gather_us = 0;
    uint64_t bucket_batch_counts[RL6_MAX_BUCKETS]{};
    uint64_t bucket_row_counts[RL6_MAX_BUCKETS]{};
    int32_t bucket_count = 0;
};

class BatchScheduler {
public:
    BatchScheduler(ShmArena *arena,
                   const Rl6DenseBatchPtrs *slots,
                   int32_t num_slots,
                   const SchedulerConfig &config);

    int32_t add_row(const SchedulerRow &row);
    /* Padded scene/action widths that would be used for this raw shape. */
    void bucket_shape(int32_t entity_count,
                      int32_t action_count,
                      int32_t &scene_len,
                      int32_t &action_len) const;
    /*
     * Returns 1 and fills `out_batch`/`out_rows` when a batch is ready,
     * 0 on timeout, -2 when stopped, -1 on internal error.
     */
    int32_t poll_ready_batch(int32_t timeout_ms,
                             Rl6ReadyBatch &out_batch,
                             std::vector<SchedulerRow> &out_rows,
                             uint64_t *out_dispatch_ns);
    void release_slot(int32_t slot_index);
    void set_drain(bool value);
    void set_stopping(bool value);
    void notify_all();
    uint64_t pending_rows() const;
    SchedulerStats stats() const;
    void clear();

private:
    struct Bucket {
        int32_t scene_len = 0;
        int32_t action_len = 0;
        int32_t stat_index = 0;
        int32_t priority = 0;
        bool hot = false;
        int32_t target_rows = 1;
        double max_wait_ms = 5.0;
        std::vector<int32_t> tiers;
        std::deque<SchedulerRow> rows;
    };

    void build_canonical_buckets();
    uint64_t next_batch_id_ = 0;
    ShmArena *arena_ = nullptr;
    const Rl6DenseBatchPtrs *slots_ = nullptr;
    int32_t num_slots_ = 1;
    SchedulerConfig config_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Bucket> buckets_;
    std::vector<uint8_t> slot_busy_;
    bool drain_ = false;
    bool stopping_ = false;
    SchedulerStats stats_;
    std::atomic<uint64_t> sum_queue_wait_us_{0};
    std::atomic<uint64_t> sum_gather_us_{0};
    int32_t canonical_count_ = 0;
};

} /* namespace rl6 */

#endif /* STPD_RL6_NATIVE_BATCH_SCHEDULER_HPP */
