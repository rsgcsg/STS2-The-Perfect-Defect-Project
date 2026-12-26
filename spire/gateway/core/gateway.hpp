#ifndef STPD_RL6_NATIVE_GATEWAY_HPP
#define STPD_RL6_NATIVE_GATEWAY_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "abi.h"
#include "batch_scheduler.hpp"
#include "dhr1_codec.hpp"
#include "episode_state.hpp"
#include "p1v3_compact.hpp"
#include "poll_backend.hpp"
#include "scorer.hpp"
#include "shm_arena.hpp"

namespace rl6 {

class Gateway;

struct PendingReceipt {
    RowBufferPtr row_bytes;
    uint64_t receipt_id = 0;
    uint32_t total_row_bytes = 0;
    uint64_t connection_id = 0;
    uint64_t connection_epoch = 0;
    uint64_t control_token = 0;
    uint64_t snapshot_id = 0;
    uint64_t pending_step = 0;
    uint8_t arm = 0;
    uint16_t action_index = 0;
    uint64_t policy_version = 0;
    uint64_t created_ns = 0;
    uint64_t reply_ns = 0;
};

class IoShard {
public:
    struct ResponseTask {
        uint64_t conn_id = 0;
        uint64_t epoch = 0;
        uint8_t bytes[kDhr1ResponseHeaderBytes]{};
        std::string detail;
        bool close_after = false;
    };

    IoShard(Gateway *gateway, uint32_t index);
    ~IoShard();

    bool init(std::string &error);
    void start();
    void request_stop();
    void join();
    void notify();

    void push_accept(int fd,
                     uint64_t connection_id,
                     uint64_t connection_epoch,
                     uint8_t arm,
                     bool is_tcp);
    void push_status_response(uint64_t connection_id,
                              uint64_t connection_epoch,
                              uint8_t status,
                              uint16_t action_index,
                              uint64_t receipt_id,
                              bool close_after = false,
                              const std::string &detail = "");
    void push_status_responses(std::vector<ResponseTask> &&tasks);
    bool add_pending(const PendingReceipt &receipt);
    bool add_pending_if_active(const PendingReceipt &receipt);
    void add_pending_batch_if_active(const std::vector<PendingReceipt> &batch,
                                     std::vector<uint8_t> &accepted);
    int take_pending(uint64_t receipt_id,
                     uint64_t connection_id,
                     uint64_t connection_epoch,
                     uint64_t control_token,
                     PendingReceipt &out);
    uint64_t pending_count() const;
    bool has_active_connection(uint64_t connection_id,
                               uint64_t connection_epoch) const;

    uint32_t index() const { return index_; }

private:
    struct Connection {
        int fd = -1;
        uint64_t conn_id = 0;
        uint64_t epoch = 0;
        uint8_t arm = 0;
        bool is_tcp = false;
        Dhr1StreamParser parser;
        std::vector<uint8_t> out;
        size_t out_offset = 0;
        bool want_write = false;
        bool close_after_write = false;
        bool registered = false;
        uint32_t armed_events = 0;
        uint64_t last_ack_ns = 0;
        // IO shard owns this connection. Only accepted ACKs advance its clocks.
        std::unordered_map<uint64_t, uint32_t> delivered_steps;
    };
    struct AcceptTask {
        int fd = -1;
        uint64_t conn_id = 0;
        uint64_t epoch = 0;
        uint8_t arm = 0;
        bool is_tcp = false;
    };

    void run();
    void process_inbox();
    void handle_accept_task(const AcceptTask &task);
    void handle_response_task(const ResponseTask &task);
    void handle_readable(Connection &conn);
    void handle_writable(Connection &conn);
    void flush_conn_now(Connection &conn);
    void handle_decide(Connection &conn, Dhr1Frame &&frame);
    void handle_commit_ack(Connection &conn, const Dhr1Frame &frame);
    void append_response(Connection &conn,
                         uint8_t status,
                         uint16_t action_index,
                         uint64_t receipt_id);
    bool flush_out(Connection &conn);
    void update_poll_events(Connection &conn);
    void close_connection(uint64_t conn_id, bool flush_tail);
    void close_all_connections();
    void expire_pending_locked(uint64_t now_ns);

    Gateway *gateway_ = nullptr;
    uint32_t index_ = 0;
    std::unique_ptr<PollBackend> poll_;
    std::thread thread_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> thread_started_{false};

    std::mutex task_mu_;
    std::deque<AcceptTask> accept_tasks_;
    std::vector<ResponseTask> response_tasks_;

    std::unordered_map<uint64_t, std::unique_ptr<Connection>> connections_;
    std::unordered_map<int, uint64_t> fd_to_conn_;
    mutable std::mutex active_mu_;
    std::unordered_map<uint64_t, uint64_t> active_epochs_;

    mutable std::mutex pending_mu_;
    std::unordered_map<uint64_t, PendingReceipt> pending_;
    uint64_t last_expire_ns_ = 0;
};

class Gateway {
public:
    struct DecodeTask {
        uint64_t receipt_id = 0;
        uint64_t connection_id = 0;
        uint64_t connection_epoch = 0;
        uint64_t control_token = 0;
        uint64_t snapshot_id = 0;
        uint64_t pending_step = 0;
        uint64_t received_ns = 0;
        uint32_t source_shard = 0;
        uint8_t arm = 0;
        std::vector<uint8_t> frame;
    };

    static std::unique_ptr<Gateway> create(const Rl6GatewayConfig &cfg,
                                           int32_t num_staging_slots,
                                           const Rl6DenseBatchPtrs *slots,
                                           int32_t max_rows,
                                           int32_t max_scene,
                                           int32_t max_action,
                                           std::string &error);
    ~Gateway();

    int32_t start();
    int32_t bound_port() const { return bound_port_; }
    void set_policy_version(uint64_t version);
    int32_t poll_batch(int32_t timeout_ms, Rl6ReadyBatch &out);
    int32_t complete_batch(uint64_t batch_id,
                           const float *scores,
                           const float *outcome_logits,
                           const float *hp,
                           int32_t action_stride);
    int32_t fail_batch(uint64_t batch_id, const char *reason);
    void get_stats(Rl6GatewayStats &out) const;
    int32_t drain_and_stop(int32_t drain_timeout_ms);

    /* Accessors used by decode/scoring/shards. */
    uint64_t next_receipt_id() { return next_receipt_id_.fetch_add(1) + 1; }
    uint64_t next_step_for_token(uint64_t control_token);
    void enqueue_decode_task(DecodeTask &&task);
    void process_decode_task(DecodeTask &&task);
    IoShard *shard(uint32_t index) {
        return index < shards_.size() ? shards_[index].get() : nullptr;
    }
    void stat_protocol_error();
    void stat_decides_received();
    void stat_refused_protocol();
    void stat_refused_unknown_text();
    void stat_refused_oversize(bool entities_oversize, bool actions_oversize);
    void stat_refused_backpressure();
    void stat_refused_scheduler();
    void stat_refused_scorer(uint64_t count = 1);
    void stat_observed_shape(uint32_t entities, uint32_t actions);
    void stat_unknown_text_fallback();
    void stat_commit_ack_rejected();
    void stat_commit_ack_received();
    void stat_commit_ack_delivered(bool greedy_observation);
    void stat_decides_delivered();
    void add_decode_us(uint64_t us);
    void add_commit_ack_us(uint64_t us);
    void add_reply_to_ack_us(uint64_t us);
    void add_ack_to_next_decide_us(uint64_t us);
    void add_score_reply_us(uint64_t us);
    void add_gpu_wait_us(uint64_t us);
    void add_frame_to_write_us(uint64_t us);
    void notify_drain();
    const std::string &page_prefix() const { return page_prefix_; }
    const std::string &unix_path() const { return unix_path_; }
    bool is_tcp() const { return is_tcp_; }
    void *poll_backend_peek() { return nullptr; }

    CompactDecodeParams decode_params() const;

private:
    friend class IoShard;
    struct ActiveBatch {
        Rl6ReadyBatch batch{};
        uint64_t dispatch_ns = 0;
        std::vector<SchedulerRow> rows;
    };

    Gateway() = default;
    bool setup_listener(std::string &error);
    void start_threads();
    void accept_loop();
    void decode_loop();
    void close_listener();
    void drain_decode_queue();
    uint64_t pending_total() const;
    size_t decode_queue_size();

    Rl6GatewayConfig raw_config_{};
    std::string bind_host_;
    uint16_t requested_port_ = 0;
    std::string unix_path_;
    std::string shm_name_;
    std::string page_prefix_;
    std::string episode_log_path_;
    std::vector<int32_t> namespace_sizes_;
    std::vector<std::string> field_path_strings_;
    std::vector<const char *> field_path_ptrs_;
    bool has_vocab_ = false;
    int32_t vocab_field_count_ = 0;
    std::vector<float> reward_table_floats_;

    int32_t num_io_shards_ = 8;
    int32_t num_decode_workers_ = 0;
    int32_t max_batch_rows_ = 256;
    int32_t max_rows_ = 0;
    int32_t max_scene_ = 0;
    int32_t max_action_ = 0;
    int32_t episode_chunk_steps_ = 32;
    int32_t audit_sample_modulus_ = 0;
    uint32_t max_policy_lag_ = 6;
    int32_t verify_crc_ = 1;
    int32_t verify_digests_ = 1;
    double greedy_worker_fraction_ = 0.0;
    bool all_greedy_ = false;
    uint32_t step_budget_ = 0;
    uint64_t sampling_seed_ = 0;

    std::unique_ptr<ShmArena> arena_;
    std::unique_ptr<Scorer> scorer_;
    std::unique_ptr<EpisodeState> episodes_;
    std::unique_ptr<BatchScheduler> scheduler_;
    int32_t num_staging_slots_ = 0;
    std::vector<Rl6DenseBatchPtrs> slots_;
    std::vector<std::unique_ptr<IoShard>> shards_;

    int listen_fd_ = -1;
    int bound_port_ = 0;
    bool is_tcp_ = false;
    bool is_unix_ = false;
    bool listener_created_ = false;
    bool unix_unlinked_ = false;
    int accept_pipe_[2] = {-1, -1};

    std::thread accept_thread_;
    std::atomic<bool> started_{false};
    std::atomic<bool> accepting_stop_{false};
    std::atomic<bool> drain_started_{false};
    std::atomic<bool> stopped_{false};
    std::mutex lifecycle_mu_;

    std::atomic<uint64_t> next_receipt_id_{0};
    std::atomic<uint64_t> next_connection_id_{0};
    static constexpr size_t kStepStripes = 16;
    struct StepStripe {
        std::mutex mu;
        std::unordered_map<uint64_t, uint64_t> token_steps;
    };
    StepStripe step_stripes_[kStepStripes];

    std::deque<DecodeTask> decode_queue_;
    std::mutex decode_mu_;
    std::condition_variable decode_cv_;
    std::thread decode_thread_;
    std::mutex decode_threads_mu_;
    std::vector<std::thread> decode_threads_;
    bool decode_stop_ = false;

    std::atomic<uint64_t> stat_connections_accepted_{0};
    std::atomic<uint64_t> stat_connections_active_{0};
    std::atomic<uint64_t> stat_decides_received_{0};
    std::atomic<uint64_t> stat_decides_delivered_{0};
    std::atomic<uint64_t> stat_decides_refused_{0};
    std::atomic<uint64_t> stat_refused_protocol_{0};
    std::atomic<uint64_t> stat_refused_unknown_text_{0};
    std::atomic<uint64_t> stat_refused_oversize_{0};
    std::atomic<uint64_t> stat_refused_oversize_entities_{0};
    std::atomic<uint64_t> stat_refused_oversize_actions_{0};
    std::atomic<uint64_t> stat_refused_backpressure_{0};
    std::atomic<uint64_t> stat_refused_scheduler_{0};
    std::atomic<uint64_t> stat_refused_scorer_{0};
    std::atomic<uint64_t> stat_max_entity_count_{0};
    std::atomic<uint64_t> stat_max_action_count_{0};
    std::atomic<uint64_t> stat_protocol_errors_{0};
    std::atomic<uint64_t> stat_unknown_text_fallbacks_{0};
    std::atomic<uint64_t> stat_commit_acks_received_{0};
    std::atomic<uint64_t> stat_commit_acks_delivered_{0};
    std::atomic<uint64_t> stat_commit_acks_rejected_{0};
    std::atomic<uint64_t> stat_trained_commits_acked_{0};
    std::atomic<uint64_t> stat_greedy_commits_acked_{0};
    std::atomic<uint64_t> stat_batches_completed_{0};
    std::atomic<uint64_t> stat_sum_decode_us_{0};
    std::atomic<uint64_t> stat_sum_commit_ack_us_{0};
    std::atomic<uint64_t> stat_sum_reply_to_ack_us_{0};
    std::atomic<uint64_t> stat_timeline_reply_to_ack_count_{0};
    std::atomic<uint64_t> stat_sum_ack_to_next_decide_us_{0};
    std::atomic<uint64_t> stat_timeline_ack_to_decide_count_{0};
    std::atomic<uint64_t> stat_sum_score_reply_us_{0};
    std::atomic<uint64_t> stat_sum_gpu_wait_us_{0};
    std::atomic<uint64_t> stat_sum_frame_to_write_us_{0};
    std::atomic<uint64_t> stat_max_frame_to_write_us_{0};

    mutable std::mutex batch_mu_;
    std::unordered_map<uint64_t, ActiveBatch> active_batches_;
    std::atomic<int32_t> active_batch_count_{0};
    uint64_t next_batch_error_id_ = 0;

    std::mutex drain_mu_;
    std::condition_variable drain_cv_;
};

} /* namespace rl6 */

#endif /* STPD_RL6_NATIVE_GATEWAY_HPP */
