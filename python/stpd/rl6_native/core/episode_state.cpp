#include "episode_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace rl6 {

namespace {

bool read_row_meta(ShmArena *arena,
                   const uint8_t *data,
                   Rl6RowMeta &meta) {
    if (arena == nullptr || data == nullptr) {
        return false;
    }
    std::memcpy(&meta, data, sizeof(Rl6RowMeta));
    return true;
}

void write_row_meta(uint8_t *data, const Rl6RowMeta &meta) {
    std::memcpy(data, &meta, sizeof(Rl6RowMeta));
}

std::string json_escape(const std::string &text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char ch : text) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    return out;
}

std::string format_double(double value) {
    if (!std::isfinite(value)) {
        return "0.0";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    std::string text(buf);
    if (text.find('.') == std::string::npos &&
        text.find('e') == std::string::npos &&
        text.find('E') == std::string::npos) {
        text += ".0";
    }
    return text;
}

} /* namespace */

EpisodeState::EpisodeState(ShmArena *arena,
                           const Scorer *scorer,
                           int32_t chunk_steps,
                           std::string page_prefix,
                           double greedy_worker_fraction,
                           int32_t audit_sample_modulus,
                           std::string episode_log_path)
    : arena_(arena),
      scorer_(scorer),
      chunk_steps_(chunk_steps),
      page_prefix_(std::move(page_prefix)),
      greedy_worker_fraction_(greedy_worker_fraction),
      audit_sample_modulus_(audit_sample_modulus),
      episode_log_path_(std::move(episode_log_path)) {
    if (chunk_steps_ < 1) {
        chunk_steps_ = 32;
    }
    if (chunk_steps_ > static_cast<int32_t>(RL6_MAX_CHUNK_ROWS)) {
        chunk_steps_ = static_cast<int32_t>(RL6_MAX_CHUNK_ROWS);
    }
    if (page_prefix_.empty()) {
        page_prefix_ = "rl6";
    }
    if (!episode_log_path_.empty()) {
        try {
            const std::filesystem::path path(episode_log_path_);
            if (path.has_parent_path()) {
                std::filesystem::create_directories(path.parent_path());
            }
        } catch (...) {
            /* The log thread reports write failures by not incrementing rows. */
        }
        log_thread_running_ = true;
        log_thread_ = std::thread(&EpisodeState::log_loop, this);
    }
}

EpisodeState::~EpisodeState() {
    flush_log();
    if (log_thread_running_) {
        {
            std::lock_guard<std::mutex> lock(log_mu_);
            log_stop_ = true;
        }
        log_cv_.notify_all();
        if (log_thread_.joinable()) {
            log_thread_.join();
        }
        log_thread_running_ = false;
    }
}

void EpisodeState::enqueue_line(std::string line) {
    if (episode_log_path_.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(log_mu_);
        if (log_stop_) {
            return;
        }
        if (log_queue_.size() >= 16384) {
            return;
        }
        log_queue_.push_back(std::move(line));
    }
    log_enqueued_.fetch_add(1);
    log_cv_.notify_one();
}

void EpisodeState::log_loop() {
    std::ofstream out;
    while (true) {
        std::vector<std::string> batch;
        {
            std::unique_lock<std::mutex> lock(log_mu_);
            log_cv_.wait(lock, [this] {
                return !log_queue_.empty() || log_stop_;
            });
            if (log_queue_.empty()) {
                if (log_stop_) {
                    return;
                }
                continue;
            }
            batch.swap(log_queue_);
            log_writing_ = true;
        }
        if (!out.is_open() || !out.good()) {
            out.close();
            out.clear();
            out.open(episode_log_path_,
                     std::ios::out | std::ios::app | std::ios::binary);
        }
        uint64_t wrote_count = 0;
        if (out.good()) {
            for (const std::string &line : batch) {
                out.write(line.data(),
                          static_cast<std::streamsize>(line.size()));
                out.put('\n');
                if (out.good()) {
                    ++wrote_count;
                } else {
                    break;
                }
            }
            out.flush();
            if (!out.good()) {
                wrote_count = 0;
            }
        }
        if (wrote_count > 0) {
            episode_log_rows_.fetch_add(wrote_count, std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lock(log_mu_);
            log_writing_ = false;
        }
        log_cv_.notify_all();
    }
}

void EpisodeState::flush_log() {
    if (!log_thread_running_) {
        return;
    }
    std::unique_lock<std::mutex> lock(log_mu_);
    log_cv_.wait(lock, [this] {
        return log_queue_.empty() && !log_writing_;
    });
}

void EpisodeState::enqueue_episode_record(const Rl6RowMeta &meta,
                                          const std::string &episode_id,
                                          const char *arm,
                                          uint64_t steps,
                                          bool save_start,
                                          bool problem,
                                          uint64_t now_wall_ns) {
    if (episode_log_path_.empty()) {
        return;
    }
    const double t = now_wall_ns != 0
                         ? static_cast<double>(now_wall_ns) / 1e9
                         : static_cast<double>(wall_ns()) / 1e9;
    const bool won = meta.outcome_class == 49;
    std::string line;
    line.reserve(256);
    line += "{\"arm\":\"";
    line += arm;
    line += "\",\"ascension\":";
    line += std::to_string(static_cast<unsigned>(meta.ascension));
    line += ",\"episode_id\":\"";
    line += json_escape(episode_id);
    line += "\",\"hp\":";
    line += format_double(static_cast<double>(meta.hp_target));
    line += ",\"outcome_class\":";
    line += std::to_string(static_cast<unsigned>(meta.outcome_class));
    line += ",\"policy_version\":";
    line += std::to_string(meta.policy_version);
    line += ",\"problem\":";
    line += problem ? "true" : "false";
    line += ",\"reward\":";
    line += format_double(static_cast<double>(meta.reward));
    line += ",\"save_start\":";
    line += save_start ? "true" : "false";
    line += ",\"steps\":";
    line += std::to_string(steps);
    line += ",\"t\":";
    line += format_double(t);
    line += ",\"won\":";
    line += won ? "true" : "false";
    line += "}";
    enqueue_line(std::move(line));
}

void EpisodeState::emit_chunk(const EpisodeBuffer &buffer,
                              const std::vector<RowRef> &rows,
                              uint32_t flags,
                              bool has_boundary,
                              const float *boundary_probs,
                              float bootstrap_value,
                              uint64_t successor_snapshot_id) {
    if (arena_ == nullptr || rows.empty() ||
        rows.size() > RL6_MAX_CHUNK_ROWS) {
        return;
    }
    const uint8_t *first_data = arena_->row_data(rows[0].offset);
    Rl6RowMeta first_meta;
    if (!read_row_meta(arena_, first_data, first_meta)) {
        return;
    }
    Rl6ChunkDescriptor desc{};
    desc.episode_key =
        fnv1a64(buffer.base_episode_id.data(), buffer.base_episode_id.size());
    desc.policy_version = buffer.version;
    desc.first_step = first_meta.step_index;
    desc.created_ns = wall_ns();
    desc.successor_snapshot_id = has_boundary ? successor_snapshot_id : 0;
    desc.row_count = static_cast<uint32_t>(rows.size());
    desc.flags = flags & ~static_cast<uint32_t>(RL6_CHUNK_FLAG_HAS_SNAPSHOT);
    if (has_boundary) {
        desc.flags |= RL6_CHUNK_FLAG_HAS_BOUNDARY;
        if (boundary_probs != nullptr) {
            std::memcpy(desc.boundary_probs, boundary_probs,
                        RL6_OUTCOME_CLASSES * sizeof(float));
        }
        desc.bootstrap_value = bootstrap_value;
        /* Mark the last emitted row as bootstrap anchored and only assert
         * HAS_SNAPSHOT when a distinct non-zero successor snapshot exists. */
        uint8_t *last_data = arena_->row_data(rows.back().offset);
        Rl6RowMeta last_meta{};
        if (read_row_meta(arena_, last_data, last_meta)) {
            if (successor_snapshot_id != 0 &&
                successor_snapshot_id != last_meta.snapshot_id) {
                desc.flags |= RL6_CHUNK_FLAG_HAS_SNAPSHOT;
            } else {
                desc.successor_snapshot_id = 0;
            }
            last_meta.flags |= RL6_ROW_FLAG_HAS_BOOTSTRAP;
            write_row_meta(last_data, last_meta);
        } else {
            desc.successor_snapshot_id = 0;
        }
    } else {
        desc.successor_snapshot_id = 0;
        desc.bootstrap_value = 0.0f;
    }
    desc.source_shard = first_meta.source_shard;
    for (size_t i = 0; i < rows.size(); ++i) {
        desc.row_offsets[i] = rows[i].offset;
        desc.row_generations[i] = rows[i].generation;
        desc.row_total_bytes[i] = rows[i].total_row_bytes;
    }
    {
        const size_t copy_len =
            std::min(buffer.key.size(),
                     static_cast<size_t>(RL6_MAX_EPISODE_ID_BYTES - 1));
        std::memcpy(desc.episode_id, buffer.key.data(), copy_len);
        desc.episode_id[copy_len] = '\0';
    }
    bool audit = false;
    if (audit_sample_modulus_ > 0) {
        const uint64_t next_seq = arena_->write_chunk_seq() + 1ULL;
        if (next_seq % static_cast<uint64_t>(audit_sample_modulus_) == 0) {
            desc.flags |= RL6_CHUNK_FLAG_AUDIT_SAMPLED;
            audit = true;
        }
    }
    uint64_t seq = 0;
    if (arena_->publish_chunk(desc, &seq)) {
        chunks_published_.fetch_add(1);
        chunk_rows_published_.fetch_add(rows.size());
        if (audit) {
            audit_chunks_emitted_.fetch_add(1);
        }
    }
}

void EpisodeState::emit_terminal_run(EpisodeBuffer &buffer) {
    while (buffer.ordered.size() > RL6_MAX_CHUNK_ROWS) {
        std::vector<RowRef> chunk(buffer.ordered.begin(),
                                  buffer.ordered.begin() + RL6_MAX_CHUNK_ROWS);
        const RowRef &successor = buffer.ordered[RL6_MAX_CHUNK_ROWS];
        uint8_t *succ_data = arena_->row_data(successor.offset);
        Rl6RowMeta succ_meta{};
        float succ_probs[RL6_OUTCOME_CLASSES]{};
        CompactRowView view;
        const bool have = read_row_meta(arena_, succ_data, succ_meta) &&
                          succ_meta.generation == successor.generation &&
                          compact_row_view(succ_data, successor.total_row_bytes,
                                           view);
        if (have) {
            read_outcome_probs(view, succ_probs);
            emit_chunk(buffer, chunk, RL6_CHUNK_FLAG_HAS_BOUNDARY,
                       true, succ_probs, succ_meta.value,
                       succ_meta.snapshot_id);
        } else {
            episode_gaps_.fetch_add(1);
            unanchored_tail_rows_dropped_.fetch_add(chunk.size());
        }
        buffer.ordered.erase(buffer.ordered.begin(),
                             buffer.ordered.begin() + RL6_MAX_CHUNK_ROWS);
    }
    std::vector<RowRef> all = buffer.ordered;
    emit_chunk(buffer, all, RL6_CHUNK_FLAG_TERMINAL, false, nullptr, 0.0f, 0);
    buffer.ordered.clear();
}

void EpisodeState::flush_buffer_force(EpisodeBuffer &buffer) {
    if (buffer.ordered.empty()) {
        return;
    }
    /* A terminal tail is emitted as a finished episode; it needs no anchor. */
    {
        const RowRef &tail = buffer.ordered.back();
        uint8_t *tail_data = arena_->row_data(tail.offset);
        Rl6RowMeta tail_meta{};
        if (read_row_meta(arena_, tail_data, tail_meta) &&
            tail_meta.generation == tail.generation &&
            (tail_meta.flags & RL6_ROW_FLAG_TERMINAL) != 0) {
            emit_terminal_run(buffer);
            return;
        }
    }
    if (buffer.ordered.size() >= 2) {
        const RowRef successor = buffer.ordered.back();
        std::vector<RowRef> chunk(buffer.ordered.begin(),
                                  buffer.ordered.end() - 1);
        uint8_t *succ_data = arena_->row_data(successor.offset);
        Rl6RowMeta succ_meta{};
        float succ_probs[RL6_OUTCOME_CLASSES]{};
        CompactRowView succ_view;
        const bool have_succ =
            read_row_meta(arena_, succ_data, succ_meta) &&
            succ_meta.generation == successor.generation &&
            compact_row_view(succ_data, successor.total_row_bytes, succ_view);
        if (have_succ) {
            read_outcome_probs(succ_view, succ_probs);
        }
        /* Split into <=32-row chunks, each anchored by its real successor. */
        while (chunk.size() > RL6_MAX_CHUNK_ROWS) {
            std::vector<RowRef> first(chunk.begin(),
                                      chunk.begin() + RL6_MAX_CHUNK_ROWS);
            const RowRef &next = chunk[RL6_MAX_CHUNK_ROWS];
            uint8_t *next_data = arena_->row_data(next.offset);
            Rl6RowMeta next_meta{};
            float next_probs[RL6_OUTCOME_CLASSES]{};
            CompactRowView next_view;
            if (read_row_meta(arena_, next_data, next_meta) &&
                next_meta.generation == next.generation &&
                compact_row_view(next_data, next.total_row_bytes, next_view)) {
                read_outcome_probs(next_view, next_probs);
                emit_chunk(buffer, first, RL6_CHUNK_FLAG_HAS_BOUNDARY,
                           true, next_probs, next_meta.value,
                           next_meta.snapshot_id);
            } else {
                episode_gaps_.fetch_add(1);
                unanchored_tail_rows_dropped_.fetch_add(first.size());
            }
            chunk.erase(chunk.begin(),
                        chunk.begin() + RL6_MAX_CHUNK_ROWS);
        }
        if (have_succ) {
            emit_chunk(buffer, chunk, RL6_CHUNK_FLAG_HAS_BOUNDARY,
                       true, succ_probs, succ_meta.value,
                       succ_meta.snapshot_id);
            unanchored_tail_rows_dropped_.fetch_add(1);
        } else {
            episode_gaps_.fetch_add(1);
            unanchored_tail_rows_dropped_.fetch_add(chunk.size() + 1);
        }
    } else {
        unanchored_tail_rows_dropped_.fetch_add(1);
    }
    buffer.ordered.clear();
}

std::string EpisodeState::create_continuation_segment(EpisodeStripe &stripe,
                                                      const std::string &base,
                                                      uint64_t step,
                                                      uint64_t connection_id) {
    const uint64_t seq = ++stripe.segment_sequence[base];
    std::string key = base + "-s" + std::to_string(seq);
    stripe.segments[base] = SegmentInfo{key, step, connection_id};
    return key;
}

std::string EpisodeState::resolve_segment(EpisodeStripe &stripe,
                                          const std::string &base,
                                          uint64_t step,
                                          uint64_t connection_id) {
    auto it = stripe.segments.find(base);
    if (it == stripe.segments.end()) {
        stripe.segments[base] = SegmentInfo{base, step, connection_id};
        return base;
    }
    if (step < it->second.start_step) {
        return create_continuation_segment(stripe, base, step, connection_id);
    }
    return it->second.key;
}

CommitResult EpisodeState::apply_commit(const CommitRequest &request) {
    CommitResult result;
    if (arena_ == nullptr || scorer_ == nullptr) {
        return result;
    }
    uint8_t *row_data = arena_->row_data(request.row_offset);
    if (row_data == nullptr) {
        return result;
    }
    Rl6RowMeta meta;
    if (!read_row_meta(arena_, row_data, meta)) {
        return result;
    }
    if (meta.generation != request.generation) {
        return result;
    }
    if (request.ack.ascension != meta.ascension) {
        CompactRowView view;
        if (compact_row_view(row_data, request.total_row_bytes, view)) {
            float probs[RL6_OUTCOME_CLASSES]{};
            read_outcome_probs(view, probs);
            meta.value = static_cast<float>(
                scorer_->expected_value(request.ack.ascension, probs));
        }
    }
    const uint64_t step = request.step_index;
    const bool save_start =
        (request.ack.next_flags & RL6_NEXT_FLAG_SAVE_START) != 0;
    const bool problem =
        (request.ack.next_flags & RL6_NEXT_FLAG_PROBLEM_SAVE) != 0;
    meta.reward = request.ack.reward;
    meta.hp_target = request.ack.hp_target;
    meta.outcome_class = request.ack.outcome_class;
    meta.ascension = request.ack.ascension;
    meta.step_index = static_cast<uint32_t>(step);
    meta.next_snapshot_id = request.next_snapshot_id;
    meta.next_flags = request.ack.next_flags;
    meta.commit_status = kReceiptDelivered;
    meta.weight = 1.0f;
    uint8_t flags = static_cast<uint8_t>(meta.flags | RL6_ROW_FLAG_COMMITTED |
                                         RL6_ROW_FLAG_HAS_OUTCOME);
    if (request.ack.terminal) {
        flags |= RL6_ROW_FLAG_TERMINAL;
    } else {
        flags &= static_cast<uint8_t>(~RL6_ROW_FLAG_TERMINAL);
    }
    if (request.ack.combat) {
        flags |= RL6_ROW_FLAG_COMBAT;
    } else {
        flags &= static_cast<uint8_t>(~RL6_ROW_FLAG_COMBAT);
    }
    if (problem) {
        flags |= RL6_ROW_FLAG_PROBLEM;
    } else {
        flags &= static_cast<uint8_t>(~RL6_ROW_FLAG_PROBLEM);
    }
    if (save_start) {
        flags |= RL6_ROW_FLAG_SAVE_START;
    } else {
        flags &= static_cast<uint8_t>(~RL6_ROW_FLAG_SAVE_START);
    }
    if (meta.arm == RL6_ARM_GREEDY) {
        flags |= RL6_ROW_FLAG_GREEDY;
    } else {
        flags &= static_cast<uint8_t>(~RL6_ROW_FLAG_GREEDY);
    }
    meta.flags = flags;
    meta.episode_key = fnv1a64(request.base_episode_id.data(),
                               request.base_episode_id.size());
    write_row_meta(row_data, meta);

    result.accepted = true;
    result.terminal = request.ack.terminal;
    const bool greedy_observation =
        meta.arm == RL6_ARM_GREEDY && greedy_worker_fraction_ > 0.0;
    if (greedy_observation) {
        result.greedy_observation = true;
        if (request.ack.terminal) {
            enqueue_episode_record(meta, request.base_episode_id, "greedy",
                                   step + 1, save_start, problem,
                                   request.now_wall_ns);
        }
        return result;
    }
    if (request.ack.terminal) {
        enqueue_episode_record(meta, request.base_episode_id, "control",
                               step + 1, save_start, problem,
                               request.now_wall_ns);
    }

    const std::string &base = request.base_episode_id;
    EpisodeStripe &stripe =
        stripes_[static_cast<size_t>(meta.episode_key) & (kEpisodeStripes - 1)];
    std::lock_guard<std::mutex> lock(stripe.mu);
    const RowRef ref{request.row_offset, request.generation,
                     request.total_row_bytes};
    std::string effective = resolve_segment(stripe, base, step,
                                            request.connection_id);
    auto buffer_it = stripe.buffers.find(effective);
    if (buffer_it != stripe.buffers.end() &&
        buffer_it->second.version != meta.policy_version) {
        EpisodeBuffer old = std::move(buffer_it->second);
        stripe.buffers.erase(buffer_it);
        const bool contiguous =
            old.has_next_step && step == old.next_step;
        bool tail_nonterminal = !old.ordered.empty();
        if (tail_nonterminal) {
            uint8_t *tail_data = arena_->row_data(old.ordered.back().offset);
            Rl6RowMeta tail_meta;
            if (read_row_meta(arena_, tail_data, tail_meta) &&
                (tail_meta.flags & RL6_ROW_FLAG_TERMINAL) != 0) {
                tail_nonterminal = false;
            }
        }
        float arriving_probs[RL6_OUTCOME_CLASSES]{};
        bool have_probs = false;
        {
            CompactRowView view;
            if (compact_row_view(row_data, request.total_row_bytes, view)) {
                read_outcome_probs(view, arriving_probs);
                have_probs = true;
            }
        }
        if (contiguous && tail_nonterminal && have_probs) {
            while (old.ordered.size() > RL6_MAX_CHUNK_ROWS) {
                std::vector<RowRef> chunk(
                    old.ordered.begin(),
                    old.ordered.begin() + RL6_MAX_CHUNK_ROWS);
                const RowRef &next = old.ordered[RL6_MAX_CHUNK_ROWS];
                uint8_t *next_data = arena_->row_data(next.offset);
                Rl6RowMeta next_meta{};
                float next_probs[RL6_OUTCOME_CLASSES]{};
                CompactRowView next_view;
                if (read_row_meta(arena_, next_data, next_meta) &&
                    next_meta.generation == next.generation &&
                    compact_row_view(next_data, next.total_row_bytes,
                                     next_view)) {
                    read_outcome_probs(next_view, next_probs);
                    emit_chunk(old, chunk, RL6_CHUNK_FLAG_HAS_BOUNDARY,
                               true, next_probs, next_meta.value,
                               next_meta.snapshot_id);
                } else {
                    episode_gaps_.fetch_add(1);
                    unanchored_tail_rows_dropped_.fetch_add(chunk.size());
                }
                old.ordered.erase(
                    old.ordered.begin(),
                    old.ordered.begin() + RL6_MAX_CHUNK_ROWS);
            }
            std::vector<RowRef> remaining = old.ordered;
            emit_chunk(old, remaining, RL6_CHUNK_FLAG_HAS_BOUNDARY,
                       true, arriving_probs, meta.value, meta.snapshot_id);
            old.ordered.clear();
        } else {
            flush_buffer_force(old);
            if (old.has_next_step && step != old.next_step) {
                episode_gaps_.fetch_add(1);
            }
        }
        const std::string new_key = create_continuation_segment(
            stripe, base, step, request.connection_id);
        EpisodeBuffer fresh;
        fresh.key = new_key;
        fresh.base_episode_id = base;
        fresh.version = meta.policy_version;
        fresh.connection_id = request.connection_id;
        auto inserted = stripe.buffers.emplace(new_key, std::move(fresh));
        effective = new_key;
        buffer_it = inserted.first;
    } else if (buffer_it == stripe.buffers.end()) {
        EpisodeBuffer fresh;
        fresh.key = effective;
        fresh.base_episode_id = base;
        fresh.version = meta.policy_version;
        fresh.connection_id = request.connection_id;
        auto inserted = stripe.buffers.emplace(effective, std::move(fresh));
        buffer_it = inserted.first;
    }
    EpisodeBuffer &buffer = buffer_it->second;
    if (!buffer.has_next_step) {
        buffer.has_next_step = true;
        buffer.next_step = step;
    }
    if (step == buffer.next_step) {
        buffer.ordered.push_back(ref);
        buffer.next_step = step + 1;
        if (request.ack.terminal) {
            emit_terminal_run(buffer);
            stripe.buffers.erase(effective);
            stripe.segments.erase(base);
        } else {
            while (buffer.ordered.size() >=
                   static_cast<size_t>(chunk_steps_) + 1) {
                std::vector<RowRef> chunk(
                    buffer.ordered.begin(),
                    buffer.ordered.begin() + chunk_steps_);
                const RowRef successor =
                    buffer.ordered[static_cast<size_t>(chunk_steps_)];
                uint8_t *succ_data = arena_->row_data(successor.offset);
                Rl6RowMeta succ_meta{};
                float succ_probs[RL6_OUTCOME_CLASSES]{};
                CompactRowView succ_view;
                if (read_row_meta(arena_, succ_data, succ_meta) &&
                    succ_meta.generation == successor.generation &&
                    compact_row_view(succ_data, successor.total_row_bytes,
                                     succ_view)) {
                    read_outcome_probs(succ_view, succ_probs);
                    emit_chunk(buffer, chunk, RL6_CHUNK_FLAG_HAS_BOUNDARY,
                               true, succ_probs, succ_meta.value,
                               succ_meta.snapshot_id);
                } else {
                    episode_gaps_.fetch_add(1);
                    unanchored_tail_rows_dropped_.fetch_add(chunk.size());
                }
                buffer.ordered.erase(
                    buffer.ordered.begin(),
                    buffer.ordered.begin() + chunk_steps_);
            }
        }
    } else if (step > buffer.next_step) {
        flush_buffer_force(buffer);
        episode_gaps_.fetch_add(1);
        stripe.buffers.erase(effective);
        const std::string new_key = create_continuation_segment(
            stripe, base, step, request.connection_id);
        EpisodeBuffer fresh;
        fresh.key = new_key;
        fresh.base_episode_id = base;
        fresh.version = meta.policy_version;
        fresh.connection_id = request.connection_id;
        fresh.has_next_step = true;
        fresh.next_step = step + 1;
        fresh.ordered.push_back(ref);
        auto inserted = stripe.buffers.emplace(new_key, std::move(fresh));
        if (request.ack.terminal) {
            emit_terminal_run(inserted.first->second);
            stripe.buffers.erase(new_key);
            stripe.segments.erase(base);
        }
    } else {
        /* A late/duplicate step cannot rewind or duplicate a segment. */
        episode_gaps_.fetch_add(1);
    }
    return result;
}

void EpisodeState::flush_connection(uint64_t connection_id) {
    for (EpisodeStripe &stripe : stripes_) {
        std::lock_guard<std::mutex> lock(stripe.mu);
        std::vector<std::string> keys;
        for (const auto &entry : stripe.buffers) {
            if (entry.second.connection_id == connection_id) {
                keys.push_back(entry.first);
            }
        }
        for (const std::string &key : keys) {
            auto it = stripe.buffers.find(key);
            if (it == stripe.buffers.end()) {
                continue;
            }
            flush_buffer_force(it->second);
            stripe.buffers.erase(it);
        }
        for (auto it = stripe.segments.begin(); it != stripe.segments.end();) {
            if (it->second.connection_id == connection_id) {
                it = stripe.segments.erase(it);
            } else {
                ++it;
            }
        }
    }
}

void EpisodeState::flush_all() {
    for (EpisodeStripe &stripe : stripes_) {
        std::lock_guard<std::mutex> lock(stripe.mu);
        std::vector<std::string> keys;
        keys.reserve(stripe.buffers.size());
        for (const auto &entry : stripe.buffers) {
            keys.push_back(entry.first);
        }
        for (const std::string &key : keys) {
            auto it = stripe.buffers.find(key);
            if (it == stripe.buffers.end()) {
                continue;
            }
            flush_buffer_force(it->second);
            stripe.buffers.erase(it);
        }
        stripe.segments.clear();
    }
}

uint64_t EpisodeState::min_buffered_offset() const {
    uint64_t min_off = std::numeric_limits<uint64_t>::max();
    for (const EpisodeStripe &stripe : stripes_) {
        std::lock_guard<std::mutex> lock(const_cast<std::mutex &>(stripe.mu));
        for (const auto &entry : stripe.buffers) {
            for (const RowRef &ref : entry.second.ordered) {
                if (ref.offset < min_off) {
                    min_off = ref.offset;
                }
            }
        }
    }
    return min_off;
}

} /* namespace rl6 */
