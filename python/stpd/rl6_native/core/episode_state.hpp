#ifndef STPD_RL6_NATIVE_EPISODE_STATE_HPP
#define STPD_RL6_NATIVE_EPISODE_STATE_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "abi.h"
#include "dhr1_codec.hpp"
#include "p1v3_compact.hpp"
#include "scorer.hpp"
#include "shm_arena.hpp"

namespace rl6 {

struct CommitRequest {
    RowBufferPtr row_bytes;
    uint32_t total_row_bytes = 0;
    uint64_t connection_id = 0;
    uint64_t connection_epoch = 0;
    uint64_t next_snapshot_id = 0;
    uint64_t step_index = 0;
    std::string base_episode_id;
    Dhr1CommitAck ack;
    uint64_t now_wall_ns = 0;
};

struct CommitResult {
    bool accepted = false;
    bool greedy_observation = false;
    bool terminal = false;
    uint64_t chunks_published = 0;
    uint64_t rows_published = 0;
    uint64_t episode_gaps = 0;
    uint64_t unanchored_dropped = 0;
};

class EpisodeState {
public:
    EpisodeState(ShmArena *arena,
                 const Scorer *scorer,
                 int32_t chunk_steps,
                 std::string page_prefix,
                 double greedy_worker_fraction,
                 int32_t audit_sample_modulus,
                 std::string episode_log_path);
    ~EpisodeState();

    EpisodeState(const EpisodeState &) = delete;
    EpisodeState &operator=(const EpisodeState &) = delete;

    CommitResult apply_commit(const CommitRequest &request);
    void abort_episode(const std::string &base_episode_id,
                       uint64_t connection_id);
    void flush_connection(uint64_t connection_id);
    void flush_all();
    void flush_log();

    uint64_t chunks_published() const { return chunks_published_.load(); }
    uint64_t chunk_rows_published() const { return chunk_rows_published_.load(); }
    uint64_t unanchored_tail_rows_dropped() const {
        return unanchored_tail_rows_dropped_.load();
    }
    uint64_t episode_gaps() const { return episode_gaps_.load(); }
    uint64_t audit_chunks_emitted() const { return audit_chunks_emitted_.load(); }
    uint64_t episode_log_rows() const { return episode_log_rows_.load(); }
    uint64_t terminal_episodes_logged() const { return log_enqueued_.load(); }
    uint64_t buffered_rows() const {
        return buffered_rows_.load(std::memory_order_relaxed);
    }

private:
    struct RowRef {
        RowBufferPtr row_bytes;
        uint32_t total_row_bytes = 0;
    };
    struct SegmentInfo {
        std::string key;
        uint64_t start_step = 0;
        uint64_t connection_id = 0;
    };
    struct EpisodeBuffer {
        std::string key;
        std::string base_episode_id;
        uint64_t version = 0;
        uint64_t connection_id = 0;
        bool has_next_step = false;
        uint64_t next_step = 0;
        std::vector<RowRef> ordered;
    };

    struct EpisodeStripe {
        std::mutex mu;
        std::unordered_map<std::string, EpisodeBuffer> buffers;
        std::unordered_map<std::string, SegmentInfo> segments;
        std::unordered_map<std::string, uint64_t> segment_sequence;
    };
    static constexpr size_t kEpisodeStripes = 64;

    bool emit_chunk(const EpisodeBuffer &buffer,
                    const std::vector<RowRef> &rows,
                    uint32_t flags,
                    bool has_boundary,
                    const float *boundary_probs,
                    float bootstrap_value,
                    uint64_t successor_snapshot_id);
    void emit_terminal_run(EpisodeBuffer &buffer);
    void flush_buffer_force(EpisodeBuffer &buffer);
    std::string create_continuation_segment(EpisodeStripe &stripe,
                                            const std::string &base,
                                            uint64_t step,
                                            uint64_t connection_id);
    std::string resolve_segment(EpisodeStripe &stripe,
                                const std::string &base,
                                uint64_t step,
                                uint64_t connection_id);
    void enqueue_episode_record(const Rl6RowMeta &meta,
                                const std::string &episode_id,
                                const char *arm,
                                uint64_t steps,
                                bool save_start,
                                bool problem,
                                uint64_t now_wall_ns,
                                const char *termination_reason = "terminal");
    void log_loop();
    void enqueue_line(std::string line);

    ShmArena *arena_ = nullptr;
    const Scorer *scorer_ = nullptr;
    int32_t chunk_steps_ = 32;
    std::string page_prefix_ = "rl6";
    double greedy_worker_fraction_ = 0.0;
    int32_t audit_sample_modulus_ = 0;
    std::string episode_log_path_;

    EpisodeStripe stripes_[kEpisodeStripes];

    std::atomic<uint64_t> chunks_published_{0};
    std::atomic<uint64_t> chunk_rows_published_{0};
    std::atomic<uint64_t> unanchored_tail_rows_dropped_{0};
    std::atomic<uint64_t> episode_gaps_{0};
    std::atomic<uint64_t> audit_chunks_emitted_{0};
    std::atomic<uint64_t> episode_log_rows_{0};
    std::atomic<uint64_t> log_enqueued_{0};
    std::atomic<uint64_t> buffered_rows_{0};

    std::mutex log_mu_;
    std::condition_variable log_cv_;
    std::thread log_thread_;
    std::vector<std::string> log_queue_;
    bool log_stop_ = false;
    bool log_writing_ = false;
    bool log_thread_running_ = false;
};

} /* namespace rl6 */

#endif /* STPD_RL6_NATIVE_EPISODE_STATE_HPP */
