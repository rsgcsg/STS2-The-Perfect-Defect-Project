#include "gateway.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

namespace rl6 {

namespace {

constexpr uint64_t kPendingTtlNs = 120ULL * 1000000000ULL;
constexpr size_t kMaxPendingReceipts = 65536;

int set_nonblocking_cloexec(int fd) {
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
        return -1;
    }
    const int fd_flags = fcntl(fd, F_GETFD, 0);
    if (fd_flags < 0 || fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC) != 0) {
        return -1;
    }
    return 0;
}

int set_tcp_nodelay(int fd) {
    int one = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
        return -1;
    }
    return 0;
}

void set_nosigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
    (void)fd;
#endif
}

ssize_t safe_send(int fd, const uint8_t *data, size_t length) {
#ifdef MSG_NOSIGNAL
    return send(fd, data, length, MSG_NOSIGNAL);
#else
    return send(fd, data, length, 0);
#endif
}

std::string hex_lower(uint64_t value, int width) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%0*llx", width,
                  static_cast<unsigned long long>(value));
    return std::string(buffer);
}

std::string make_episode_id(const std::string &prefix,
                            uint64_t connection_id,
                            uint64_t ack_episode_id,
                            uint64_t control_token) {
    if (ack_episode_id != 0) {
        return prefix + "-c" + hex_lower(connection_id, 8) + "-ep" +
               hex_lower(ack_episode_id, 16);
    }
    return prefix + "-c" + hex_lower(connection_id, 8) + "-control-" +
           hex_lower(control_token, 16);
}

std::string make_oversize_detail(uint16_t entities,
                                 uint16_t actions,
                                 int32_t max_scene,
                                 int32_t max_action,
                                 int32_t padded_scene,
                                 int32_t padded_action,
                                 bool entity_oversize,
                                 bool action_oversize) {
    std::string detail;
    if (entity_oversize) {
        detail = "rl6_oversize_entities: entities=" +
                 std::to_string(entities) +
                 " max_scene=" + std::to_string(max_scene);
        if (static_cast<int32_t>(entities) <= max_scene) {
            detail += " padded_scene=" + std::to_string(padded_scene);
        }
    }
    if (action_oversize) {
        if (!detail.empty()) {
            detail += "; ";
        }
        detail += "rl6_oversize_actions: actions=" +
                  std::to_string(actions) +
                  " max_action=" + std::to_string(max_action);
        if (static_cast<int32_t>(actions) <= max_action) {
            detail += " padded_action=" + std::to_string(padded_action);
        }
    }
    return detail;
}

void update_atomic_max(std::atomic<uint64_t> &target, uint64_t value) {
    uint64_t previous = target.load(std::memory_order_relaxed);
    while (value > previous &&
           !target.compare_exchange_weak(previous, value,
                                         std::memory_order_relaxed)) {
    }
}

} /* namespace */

/* ------------------------------ IoShard ------------------------------ */

IoShard::IoShard(Gateway *gateway, uint32_t index)
    : gateway_(gateway), index_(index) {}

IoShard::~IoShard() {
    request_stop();
    join();
    if (poll_) {
        poll_->close_backend();
    }
}

bool IoShard::init(std::string &error) {
    poll_ = PollBackend::create();
    if (!poll_) {
        error = "rl6_poll_backend_create_failed";
        return false;
    }
    return poll_->init(error);
}

void IoShard::notify() {
    if (poll_) {
        poll_->wake();
    }
}

void IoShard::start() {
    if (thread_started_.exchange(true)) {
        return;
    }
    thread_ = std::thread(&IoShard::run, this);
}

void IoShard::request_stop() {
    stop_requested_.store(true);
    notify();
}

void IoShard::join() {
    if (thread_started_.exchange(false)) {
        if (thread_.joinable()) {
            thread_.join();
        }
    }
}

void IoShard::push_accept(int fd,
                          uint64_t connection_id,
                          uint64_t connection_epoch,
                          uint8_t arm,
                          bool is_tcp) {
    AcceptTask task;
    task.fd = fd;
    task.conn_id = connection_id;
    task.epoch = connection_epoch;
    task.arm = arm;
    task.is_tcp = is_tcp;
    {
        std::lock_guard<std::mutex> lock(task_mu_);
        accept_tasks_.push_back(task);
    }
    notify();
}

void IoShard::push_status_response(uint64_t connection_id,
                                   uint64_t connection_epoch,
                                   uint8_t status,
                                   uint16_t action_index,
                                   uint64_t receipt_id,
                                   bool close_after,
                                   const std::string &detail) {
    ResponseTask task;
    task.conn_id = connection_id;
    task.epoch = connection_epoch;
    task.close_after = close_after;
    task.detail = detail;
    dhr1_encode_response(task.bytes, status, action_index, receipt_id,
                         static_cast<uint32_t>(detail.size()));
    bool should_wake = false;
    {
        std::lock_guard<std::mutex> lock(task_mu_);
        should_wake = response_tasks_.empty();
        response_tasks_.push_back(task);
    }
    if (should_wake) {
        notify();
    }
}

void IoShard::push_status_responses(std::vector<ResponseTask> &&tasks) {
    if (tasks.empty()) {
        return;
    }
    bool should_wake = false;
    {
        std::lock_guard<std::mutex> lock(task_mu_);
        should_wake = response_tasks_.empty();
        if (response_tasks_.empty()) {
            response_tasks_.swap(tasks);
        } else {
            response_tasks_.insert(response_tasks_.end(), tasks.begin(),
                                   tasks.end());
        }
    }
    if (should_wake) {
        notify();
    }
}

void IoShard::expire_pending_locked(uint64_t now_ns) {
    constexpr uint64_t kExpireIntervalNs = 1000000000ULL; /* 1 s */
    if (last_expire_ns_ != 0 && now_ns < last_expire_ns_ + kExpireIntervalNs) {
        return;
    }
    last_expire_ns_ = now_ns;
    for (auto it = pending_.begin(); it != pending_.end();) {
        if (now_ns > it->second.created_ns &&
            now_ns - it->second.created_ns > kPendingTtlNs) {
            it = pending_.erase(it);
        } else {
            ++it;
        }
    }
}

bool IoShard::add_pending(const PendingReceipt &receipt) {
    std::lock_guard<std::mutex> lock(pending_mu_);
    const uint64_t now = monotonic_ns();
    expire_pending_locked(now);
    while (pending_.size() >= kMaxPendingReceipts) {
        auto oldest = pending_.begin();
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (it->second.created_ns < oldest->second.created_ns) {
                oldest = it;
            }
        }
        if (oldest == pending_.end()) {
            break;
        }
        pending_.erase(oldest);
    }
    pending_[receipt.receipt_id] = receipt;
    return true;
}

bool IoShard::add_pending_if_active(const PendingReceipt &receipt) {
    std::lock_guard<std::mutex> lock(pending_mu_);
    {
        std::lock_guard<std::mutex> active_lock(active_mu_);
        auto active = active_epochs_.find(receipt.connection_id);
        if (active == active_epochs_.end() ||
            active->second != receipt.connection_epoch) {
            return false;
        }
    }
    const uint64_t now = monotonic_ns();
    expire_pending_locked(now);
    while (pending_.size() >= kMaxPendingReceipts) {
        auto oldest = pending_.begin();
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (it->second.created_ns < oldest->second.created_ns) {
                oldest = it;
            }
        }
        if (oldest == pending_.end()) {
            break;
        }
        pending_.erase(oldest);
    }
    pending_[receipt.receipt_id] = receipt;
    return true;
}

void IoShard::add_pending_batch_if_active(
    const std::vector<PendingReceipt> &batch,
    std::vector<uint8_t> &accepted) {
    accepted.assign(batch.size(), 0);
    if (batch.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(pending_mu_);
    const uint64_t now = monotonic_ns();
    expire_pending_locked(now);
    {
        std::lock_guard<std::mutex> active_lock(active_mu_);
        for (size_t i = 0; i < batch.size(); ++i) {
            auto active = active_epochs_.find(batch[i].connection_id);
            if (active != active_epochs_.end() &&
                active->second == batch[i].connection_epoch) {
                accepted[i] = 1;
            }
        }
    }
    for (size_t i = 0; i < batch.size(); ++i) {
        if (!accepted[i]) {
            continue;
        }
        if (pending_.size() >= kMaxPendingReceipts) {
            auto oldest = pending_.begin();
            for (auto it = pending_.begin(); it != pending_.end(); ++it) {
                if (it->second.created_ns < oldest->second.created_ns) {
                    oldest = it;
                }
            }
            if (oldest != pending_.end()) {
                pending_.erase(oldest);
            }
        }
        pending_[batch[i].receipt_id] = batch[i];
    }
}

int IoShard::take_pending(uint64_t receipt_id,
                          uint64_t connection_id,
                          uint64_t connection_epoch,
                          uint64_t control_token,
                          PendingReceipt &out) {
    std::lock_guard<std::mutex> lock(pending_mu_);
    const uint64_t now = monotonic_ns();
    expire_pending_locked(now);
    auto it = pending_.find(receipt_id);
    if (it == pending_.end()) {
        return 1;
    }
    if (it->second.connection_id != connection_id ||
        it->second.connection_epoch != connection_epoch) {
        return 2; /* wrong connection: preserve the pending row */
    }
    const PendingReceipt entry = it->second;
    pending_.erase(it);
    if (control_token != 0 && entry.control_token != control_token) {
        return 3;
    }
    out = entry;
    return 0;
}

uint64_t IoShard::pending_count() const {
    std::lock_guard<std::mutex> lock(pending_mu_);
    return static_cast<uint64_t>(pending_.size());
}

bool IoShard::has_active_connection(uint64_t connection_id,
                                    uint64_t connection_epoch) const {
    std::lock_guard<std::mutex> lock(active_mu_);
    auto it = active_epochs_.find(connection_id);
    return it != active_epochs_.end() && it->second == connection_epoch;
}

void IoShard::handle_accept_task(const AcceptTask &task) {
    if (stop_requested_.load()) {
        close(task.fd);
        return;
    }
    if (set_nonblocking_cloexec(task.fd) != 0) {
        close(task.fd);
        return;
    }
    if (task.is_tcp) {
        (void)set_tcp_nodelay(task.fd);
    }
    set_nosigpipe(task.fd);
    auto conn = std::make_unique<Connection>();
    conn->fd = task.fd;
    conn->conn_id = task.conn_id;
    conn->epoch = task.epoch;
    conn->arm = task.arm;
    conn->is_tcp = task.is_tcp;
    const uint64_t conn_id = conn->conn_id;
    if (poll_ == nullptr || poll_->add(conn->fd, kPollRead) != 0) {
        close(conn->fd);
        return;
    }
    conn->registered = true;
    conn->armed_events = kPollRead;
    fd_to_conn_[conn->fd] = conn_id;
    connections_[conn_id] = std::move(conn);
    {
        std::lock_guard<std::mutex> lock(active_mu_);
        active_epochs_[conn_id] = task.epoch;
    }
    if (gateway_ != nullptr) {
        gateway_->stat_connections_active_.fetch_add(1,
                                                     std::memory_order_relaxed);
    }
}

void IoShard::handle_response_task(const ResponseTask &task) {
    auto it = connections_.find(task.conn_id);
    if (it == connections_.end() || it->second->epoch != task.epoch ||
        it->second->close_after_write) {
        return;
    }
    Connection &conn = *it->second;
    conn.out.insert(conn.out.end(), task.bytes,
                    task.bytes + kDhr1ResponseHeaderBytes);
    if (!task.detail.empty()) {
        conn.out.insert(conn.out.end(), task.detail.begin(),
                        task.detail.end());
    }
    if (task.close_after) {
        conn.close_after_write = true;
    }
    flush_conn_now(conn);
}

void IoShard::process_inbox() {
    std::deque<AcceptTask> accepts;
    std::vector<ResponseTask> responses;
    {
        std::lock_guard<std::mutex> lock(task_mu_);
        accepts.swap(accept_tasks_);
        responses.swap(response_tasks_);
    }
    for (const AcceptTask &task : accepts) {
        handle_accept_task(task);
    }
    for (const ResponseTask &task : responses) {
        handle_response_task(task);
    }
}

void IoShard::append_response(Connection &conn,
                              uint8_t status,
                              uint16_t action_index,
                              uint64_t receipt_id) {
    uint8_t bytes[kDhr1ResponseHeaderBytes];
    dhr1_encode_response(bytes, status, action_index, receipt_id);
    conn.out.insert(conn.out.end(), bytes, bytes + kDhr1ResponseHeaderBytes);
}

bool IoShard::flush_out(Connection &conn) {
    while (conn.out_offset < conn.out.size()) {
        const ssize_t sent = safe_send(
            conn.fd, conn.out.data() + conn.out_offset,
            conn.out.size() - conn.out_offset);
        if (sent > 0) {
            conn.out_offset += static_cast<size_t>(sent);
            continue;
        }
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            conn.want_write = true;
            return true;
        }
        return false;
    }
    conn.out.clear();
    conn.out_offset = 0;
    conn.want_write = false;
    return true;
}

void IoShard::update_poll_events(Connection &conn) {
    if (poll_ == nullptr || !conn.registered) {
        return;
    }
    uint32_t events = 0;
    if (!conn.close_after_write) {
        events |= kPollRead;
    }
    if (conn.out_offset < conn.out.size() || conn.want_write) {
        events |= kPollWrite;
    }
    if (events == conn.armed_events) {
        return;
    }
    if (poll_->mod(conn.fd, events) == 0) {
        conn.armed_events = events;
    }
}

void IoShard::flush_conn_now(Connection &conn) {
    const uint64_t conn_id = conn.conn_id;
    if (conn.out_offset < conn.out.size()) {
        if (!flush_out(conn)) {
            close_connection(conn_id, true);
            return;
        }
    }
    if (conn.close_after_write && conn.out_offset >= conn.out.size()) {
        close_connection(conn_id, true);
        return;
    }
    update_poll_events(conn);
}

void IoShard::handle_writable(Connection &conn) {
    flush_conn_now(conn);
}

void IoShard::close_connection(uint64_t conn_id, bool flush_tail) {
    auto it = connections_.find(conn_id);
    if (it == connections_.end()) {
        return;
    }
    Connection &conn = *it->second;
    if (poll_ != nullptr && conn.fd >= 0) {
        (void)poll_->del(conn.fd);
    }
    if (conn.fd >= 0) {
        fd_to_conn_.erase(conn.fd);
        close(conn.fd);
        conn.fd = -1;
    }
    {
        std::lock_guard<std::mutex> lock(active_mu_);
        auto active = active_epochs_.find(conn_id);
        if (active != active_epochs_.end() &&
            active->second == conn.epoch) {
            active_epochs_.erase(active);
        }
    }
    connections_.erase(it);
    {
        std::lock_guard<std::mutex> lock(pending_mu_);
        for (auto pit = pending_.begin(); pit != pending_.end();) {
            if (pit->second.connection_id == conn_id) {
                pit = pending_.erase(pit);
            } else {
                ++pit;
            }
        }
    }
    if (gateway_ != nullptr) {
        if (flush_tail && gateway_->episodes_) {
            gateway_->episodes_->flush_connection(conn_id);
        }
        {
            uint64_t prev = gateway_->stat_connections_active_.load(
                std::memory_order_relaxed);
            while (prev > 0 &&
                   !gateway_->stat_connections_active_.compare_exchange_weak(
                       prev, prev - 1, std::memory_order_relaxed)) {
            }
        }
        gateway_->notify_drain();
    }
}

void IoShard::close_all_connections() {
    std::vector<uint64_t> ids;
    ids.reserve(connections_.size());
    for (const auto &entry : connections_) {
        ids.push_back(entry.first);
    }
    for (uint64_t id : ids) {
        close_connection(id, true);
    }
    std::deque<AcceptTask> accepts;
    {
        std::lock_guard<std::mutex> lock(task_mu_);
        accepts.swap(accept_tasks_);
        response_tasks_.clear();
    }
    for (const AcceptTask &task : accepts) {
        if (task.fd >= 0) {
            close(task.fd);
        }
    }
}

void IoShard::handle_decide(Connection &conn, Dhr1Frame &&frame) {
    if (gateway_ == nullptr) {
        return;
    }
    gateway_->stat_decides_received();
    const uint64_t now = monotonic_ns();
    if (conn.last_ack_ns != 0 && now >= conn.last_ack_ns) {
        gateway_->add_ack_to_next_decide_us((now - conn.last_ack_ns) / 1000ULL);
    }
    Gateway::DecodeTask task;
    task.connection_id = conn.conn_id;
    task.connection_epoch = conn.epoch;
    task.control_token = frame.header.control_token;
    task.snapshot_id = frame.header.snapshot_id;
    if (gateway_->step_budget_ != 0) {
        const auto it = conn.delivered_steps.find(task.control_token);
        task.pending_step = it == conn.delivered_steps.end() ? 0 : it->second;
    } else {
        task.pending_step = gateway_->next_step_for_token(task.control_token);
    }
    task.received_ns = now;
    task.source_shard = index_;
    if (!gateway_->all_greedy_) {
        if ((frame.header.flags & kDhr1FlagGreedyArm) != 0) {
            conn.arm = static_cast<uint8_t>(RL6_ARM_GREEDY);
        } else if ((frame.header.flags & kDhr1FlagControlArm) != 0) {
            conn.arm = static_cast<uint8_t>(RL6_ARM_CONTROL);
        }
    }
    task.arm = conn.arm;
    task.frame = std::move(frame.frame);
    gateway_->enqueue_decode_task(std::move(task));
}

void IoShard::handle_commit_ack(Connection &conn, const Dhr1Frame &frame) {
    if (gateway_ == nullptr) {
        return;
    }
    gateway_->stat_commit_ack_received();
    const Dhr1CommitAck &ack = frame.ack;
    const uint64_t now = monotonic_ns();
    PendingReceipt pending;
    const int pending_status =
        take_pending(ack.receipt_id, conn.conn_id, conn.epoch,
                     frame.header.control_token, pending);
    if (pending_status != 0) {
        gateway_->stat_commit_ack_rejected();
        append_response(conn, kReceiptNotStarted, 0, ack.receipt_id);
        return;
    }
    if (pending.reply_ns != 0 && now >= pending.reply_ns) {
        gateway_->add_reply_to_ack_us((now - pending.reply_ns) / 1000ULL);
    }
    const std::string base_episode = make_episode_id(
        gateway_->page_prefix_, conn.conn_id, ack.episode_id,
        pending.control_token);
    const uint32_t budget = gateway_->step_budget_;
    const bool budget_loss = (ack.next_flags & RL6_NEXT_FLAG_BUDGET_LOSS) != 0;
    if (ack.commit_status != kReceiptDelivered) {
        conn.delivered_steps.erase(pending.control_token);
        gateway_->stat_commit_ack_rejected();
        gateway_->episodes_->abort_episode(base_episode, conn.conn_id);
        append_response(conn, kReceiptDelivered, 0, ack.receipt_id);
        gateway_->notify_drain();
        return;
    }
    // Another decision may have been outstanding on this token. Its input
    // fraction must still describe the step the host actually delivered.
    if (budget != 0 || budget_loss) {
        const auto it = conn.delivered_steps.find(pending.control_token);
        const uint32_t delivered = it == conn.delivered_steps.end() ? 0 : it->second;
        if (budget == 0 || pending.pending_step != delivered ||
            ack.step_index != delivered || delivered >= budget ||
            (ack.next_flags & RL6_NEXT_FLAG_TRUNCATED) != 0 ||
            (budget_loss && delivered + 1 != budget) ||
            (!ack.terminal && delivered + 1 == budget)) {
            gateway_->stat_commit_ack_rejected();
            gateway_->episodes_->abort_episode(base_episode, conn.conn_id);
            append_response(conn, kReceiptUnknown, 0, ack.receipt_id);
            gateway_->notify_drain();
            return;
        }
    }
    const uint64_t step =
        ack.episode_id != 0
            ? ack.step_index
            : (ack.step_index != 0 ? ack.step_index : pending.pending_step);
    CommitRequest request;
    request.row_bytes = std::move(pending.row_bytes);
    request.total_row_bytes = pending.total_row_bytes;
    request.connection_id = conn.conn_id;
    request.connection_epoch = conn.epoch;
    request.next_snapshot_id = frame.header.snapshot_id;
    request.step_index = step;
    request.base_episode_id = base_episode;
    request.ack = ack;
    request.now_wall_ns = wall_ns();
    const uint64_t commit_start = monotonic_ns();
    const CommitResult result =
        gateway_->episodes_->apply_commit(request);
    if (!result.accepted) {
        gateway_->stat_commit_ack_rejected();
        append_response(conn, kReceiptNotStarted, 0, ack.receipt_id);
        return;
    }
    const uint64_t commit_end = monotonic_ns();
    if (commit_end >= commit_start) {
        gateway_->add_commit_ack_us((commit_end - commit_start) / 1000ULL);
    }
    if (budget != 0) {
        if (ack.terminal) {
            conn.delivered_steps.erase(pending.control_token);
        } else {
            conn.delivered_steps[pending.control_token] = static_cast<uint32_t>(step + 1);
        }
    }
    gateway_->stat_commit_ack_delivered(result.greedy_observation);
    conn.last_ack_ns = commit_end;
    append_response(conn, kReceiptDelivered, 0, ack.receipt_id);
    gateway_->notify_drain();
}

void IoShard::handle_readable(Connection &conn) {
    uint8_t buffer[65536];
    while (true) {
        const ssize_t received = recv(conn.fd, buffer, sizeof(buffer), 0);
        if (received > 0) {
            conn.parser.append(buffer, static_cast<size_t>(received));
            while (!conn.close_after_write) {
                Dhr1Frame frame;
                std::string error;
                bool close_conn = false;
                const int status =
                    conn.parser.next(frame, error, close_conn);
                if (status == 0) {
                    break;
                }
                if (status < 0) {
                    if (gateway_ != nullptr) {
                        gateway_->stat_protocol_error();
                        gateway_->stat_refused_protocol();
                        if (!close_conn) {
                            gateway_->stat_commit_ack_rejected();
                        }
                    }
                    append_response(conn, kReceiptEnvCrash, 0, 0);
                    if (close_conn) {
                        conn.close_after_write = true;
                        break;
                    }
                    continue;
                }
                if (frame.is_commit_ack) {
                    handle_commit_ack(conn, frame);
                } else {
                    handle_decide(conn, std::move(frame));
                }
            }
            if (conn.close_after_write) {
                flush_conn_now(conn);
                return;
            }
        } else if (received == 0) {
            close_connection(conn.conn_id, true);
            return;
        } else {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            close_connection(conn.conn_id, true);
            return;
        }
    }
    flush_conn_now(conn);
}

void IoShard::run() {
    PollEvent events[256];
    while (!stop_requested_.load()) {
        process_inbox();
        if (stop_requested_.load()) {
            break;
        }
        const int count = poll_ != nullptr
                              ? poll_->wait(events, 256, 100)
                              : 0;
        if (count < 0) {
            continue;
        }
        if (count == 0) {
            continue;
        }
        for (int i = 0; i < count; ++i) {
            if ((events[i].events & kPollWake) != 0) {
                continue;
            }
            const int fd = events[i].fd;
            auto fd_it = fd_to_conn_.find(fd);
            if (fd_it == fd_to_conn_.end()) {
                if (poll_ != nullptr) {
                    (void)poll_->del(fd);
                }
                continue;
            }
            const uint64_t conn_id = fd_it->second;
            auto conn_it = connections_.find(conn_id);
            if (conn_it == connections_.end()) {
                continue;
            }
            Connection &conn = *conn_it->second;
            if ((events[i].events & (kPollRead | kPollHup | kPollError)) != 0 &&
                !conn.close_after_write) {
                handle_readable(conn);
                if (connections_.find(conn_id) == connections_.end()) {
                    continue;
                }
            }
            if ((events[i].events & kPollWrite) != 0) {
                auto write_it = connections_.find(conn_id);
                if (write_it != connections_.end()) {
                    handle_writable(*write_it->second);
                }
            }
        }
        process_inbox();
        if (stop_requested_.load()) {
            break;
        }
    }
    close_all_connections();
    {
        std::lock_guard<std::mutex> lock(pending_mu_);
        pending_.clear();
    }
    if (gateway_ != nullptr) {
        gateway_->notify_drain();
    }
}

/* ------------------------------ Gateway ------------------------------ */

Gateway::~Gateway() {
    if (started_.load() && !stopped_.load()) {
        /* Best-effort cleanup if the caller forgot to stop. */
        drain_and_stop(0);
    }
    for (auto &shard : shards_) {
        if (shard) {
            shard->request_stop();
            shard->join();
        }
    }
    if (accept_thread_.joinable()) {
        accepting_stop_.store(true);
        if (accept_pipe_[1] >= 0) {
            const uint8_t byte = 1;
            const ssize_t ignored = write(accept_pipe_[1], &byte, 1);
            (void)ignored;
        }
        accept_thread_.join();
    }
    close_listener();
    scheduler_.reset();
    episodes_.reset();
    scorer_.reset();
    if (arena_) {
        arena_->close_region();
        arena_.reset();
    }
}

uint64_t Gateway::next_step_for_token(uint64_t control_token) {
    StepStripe &stripe =
        step_stripes_[static_cast<size_t>(control_token) & (kStepStripes - 1)];
    std::lock_guard<std::mutex> lock(stripe.mu);
    auto it = stripe.token_steps.find(control_token);
    const uint64_t step = it == stripe.token_steps.end() ? 0 : it->second;
    if (stripe.token_steps.size() > 4096) {
        stripe.token_steps.clear();
    }
    stripe.token_steps[control_token] = step + 1;
    return step;
}

void Gateway::stat_protocol_error() {
    stat_protocol_errors_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_decides_received() {
    stat_decides_received_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_refused_protocol() {
    stat_decides_refused_.fetch_add(1, std::memory_order_relaxed);
    stat_refused_protocol_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_refused_unknown_text() {
    stat_decides_refused_.fetch_add(1, std::memory_order_relaxed);
    stat_refused_unknown_text_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_refused_oversize(bool entities_oversize,
                                    bool actions_oversize) {
    stat_decides_refused_.fetch_add(1, std::memory_order_relaxed);
    stat_refused_oversize_.fetch_add(1, std::memory_order_relaxed);
    if (entities_oversize) {
        stat_refused_oversize_entities_.fetch_add(
            1, std::memory_order_relaxed);
    }
    if (actions_oversize) {
        stat_refused_oversize_actions_.fetch_add(
            1, std::memory_order_relaxed);
    }
}

void Gateway::stat_refused_backpressure() {
    stat_decides_refused_.fetch_add(1, std::memory_order_relaxed);
    stat_refused_backpressure_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_refused_scheduler() {
    stat_decides_refused_.fetch_add(1, std::memory_order_relaxed);
    stat_refused_scheduler_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_refused_scorer(uint64_t count) {
    if (count == 0) {
        return;
    }
    stat_decides_refused_.fetch_add(count, std::memory_order_relaxed);
    stat_refused_scorer_.fetch_add(count, std::memory_order_relaxed);
}

void Gateway::stat_observed_shape(uint32_t entities, uint32_t actions) {
    update_atomic_max(stat_max_entity_count_,
                      static_cast<uint64_t>(entities));
    update_atomic_max(stat_max_action_count_,
                      static_cast<uint64_t>(actions));
}

void Gateway::stat_unknown_text_fallback() {
    stat_unknown_text_fallbacks_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_commit_ack_received() {
    stat_commit_acks_received_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_commit_ack_rejected() {
    stat_commit_acks_rejected_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::stat_commit_ack_delivered(bool greedy_observation) {
    stat_commit_acks_delivered_.fetch_add(1, std::memory_order_relaxed);
    if (greedy_observation) {
        stat_greedy_commits_acked_.fetch_add(1, std::memory_order_relaxed);
    } else {
        stat_trained_commits_acked_.fetch_add(1, std::memory_order_relaxed);
    }
}

void Gateway::stat_decides_delivered() {
    stat_decides_delivered_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::add_decode_us(uint64_t us) {
    stat_sum_decode_us_.fetch_add(us, std::memory_order_relaxed);
}

void Gateway::add_commit_ack_us(uint64_t us) {
    stat_sum_commit_ack_us_.fetch_add(us, std::memory_order_relaxed);
}

void Gateway::add_reply_to_ack_us(uint64_t us) {
    stat_sum_reply_to_ack_us_.fetch_add(us, std::memory_order_relaxed);
    stat_timeline_reply_to_ack_count_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::add_ack_to_next_decide_us(uint64_t us) {
    stat_sum_ack_to_next_decide_us_.fetch_add(us, std::memory_order_relaxed);
    stat_timeline_ack_to_decide_count_.fetch_add(1, std::memory_order_relaxed);
}

void Gateway::add_score_reply_us(uint64_t us) {
    stat_sum_score_reply_us_.fetch_add(us, std::memory_order_relaxed);
}

void Gateway::add_gpu_wait_us(uint64_t us) {
    stat_sum_gpu_wait_us_.fetch_add(us, std::memory_order_relaxed);
}

void Gateway::add_frame_to_write_us(uint64_t us) {
    stat_sum_frame_to_write_us_.fetch_add(us, std::memory_order_relaxed);
    uint64_t prev = stat_max_frame_to_write_us_.load(std::memory_order_relaxed);
    while (us > prev &&
           !stat_max_frame_to_write_us_.compare_exchange_weak(
               prev, us, std::memory_order_relaxed)) {
    }
}

void Gateway::notify_drain() {
    if (drain_started_.load(std::memory_order_relaxed)) {
        drain_cv_.notify_all();
    }
}

CompactDecodeParams Gateway::decode_params() const {
    CompactDecodeParams params;
    params.schema_hash_u64 = raw_config_.schema_hash_u64;
    params.expected_vocab_version = raw_config_.vocab_version_token;
    params.have_vocab = has_vocab_ ? 1 : 0;
    params.namespace_sizes = has_vocab_ ? namespace_sizes_.data() : nullptr;
    params.field_paths = has_vocab_ ? field_path_ptrs_.data() : nullptr;
    params.field_path_count = has_vocab_ ? vocab_field_count_ : 0;
    params.verify_crc = verify_crc_;
    params.verify_digests = verify_digests_;
    return params;
}

bool Gateway::setup_listener(std::string &error) {
    if (accept_pipe_[0] < 0) {
        if (pipe(accept_pipe_) != 0) {
            error = std::string("rl6_accept_pipe_failed:") +
                    std::strerror(errno);
            return false;
        }
        (void)set_nonblocking_cloexec(accept_pipe_[0]);
        (void)set_nonblocking_cloexec(accept_pipe_[1]);
    }
    if (is_unix_) {
        struct sockaddr_un addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        if (unix_path_.size() >= sizeof(addr.sun_path)) {
            error = "rl6_unix_path_too_long";
            return false;
        }
        std::memcpy(addr.sun_path, unix_path_.c_str(), unix_path_.size() + 1);
        unlink(unix_path_.c_str());
        const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            error = std::string("rl6_unix_socket_failed:") +
                    std::strerror(errno);
            return false;
        }
        if (bind(fd, reinterpret_cast<struct sockaddr *>(&addr),
                 sizeof(addr)) != 0) {
            error = std::string("rl6_unix_bind_failed:") +
                    std::strerror(errno);
            close(fd);
            return false;
        }
        if (listen(fd, 4096) != 0) {
            error = std::string("rl6_unix_listen_failed:") +
                    std::strerror(errno);
            close(fd);
            unlink(unix_path_.c_str());
            return false;
        }
        if (set_nonblocking_cloexec(fd) != 0) {
            error = "rl6_unix_nonblocking_failed";
            close(fd);
            unlink(unix_path_.c_str());
            return false;
        }
        listen_fd_ = fd;
        bound_port_ = 0;
        is_tcp_ = false;
        is_unix_ = true;
        unix_unlinked_ = false;
        listener_created_ = true;
        return true;
    }
    struct addrinfo hints;
    std::memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo *results = nullptr;
    const std::string service = std::to_string(requested_port_);
    const char *node = bind_host_.empty() ? nullptr : bind_host_.c_str();
    const int rc = getaddrinfo(node, service.c_str(), &hints, &results);
    if (rc != 0 || results == nullptr) {
        error = std::string("rl6_tcp_getaddrinfo_failed:") +
                gai_strerror(rc);
        return false;
    }
    int bound_fd = -1;
    int bound_port = 0;
    for (struct addrinfo *ai = results; ai != nullptr; ai = ai->ai_next) {
        const int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) {
            continue;
        }
        int one = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) != 0) {
            close(fd);
            continue;
        }
        if (listen(fd, 4096) != 0) {
            close(fd);
            continue;
        }
        if (set_nonblocking_cloexec(fd) != 0) {
            close(fd);
            continue;
        }
        struct sockaddr_storage local;
        socklen_t local_len = sizeof(local);
        if (getsockname(fd, reinterpret_cast<struct sockaddr *>(&local),
                        &local_len) == 0) {
            if (local.ss_family == AF_INET) {
                bound_port = ntohs(
                    reinterpret_cast<struct sockaddr_in *>(&local)->sin_port);
            } else if (local.ss_family == AF_INET6) {
                bound_port = ntohs(
                    reinterpret_cast<struct sockaddr_in6 *>(&local)->sin6_port);
            }
        }
        bound_fd = fd;
        break;
    }
    freeaddrinfo(results);
    if (bound_fd < 0) {
        error = std::string("rl6_tcp_bind_failed:") + std::strerror(errno);
        return false;
    }
    listen_fd_ = bound_fd;
    bound_port_ = bound_port;
    is_tcp_ = true;
    is_unix_ = false;
    listener_created_ = true;
    return true;
}

void Gateway::close_listener() {
    if (listen_fd_ >= 0) {
        close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_pipe_[0] >= 0) {
        close(accept_pipe_[0]);
        accept_pipe_[0] = -1;
    }
    if (accept_pipe_[1] >= 0) {
        close(accept_pipe_[1]);
        accept_pipe_[1] = -1;
    }
    if (is_unix_ && !unix_unlinked_ && !unix_path_.empty()) {
        unlink(unix_path_.c_str());
        unix_unlinked_ = true;
    }
    listener_created_ = false;
}

void Gateway::accept_loop() {
    uint32_t next_shard = 0;
    struct pollfd pfds[2];
    pfds[0].fd = listen_fd_;
    pfds[0].events = POLLIN;
    pfds[0].revents = 0;
    pfds[1].fd = accept_pipe_[0];
    pfds[1].events = POLLIN;
    pfds[1].revents = 0;
    while (!accepting_stop_.load()) {
        const int ready = poll(pfds, 2, -1);
        if (ready < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if ((pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
            break;
        }
        if ((pfds[0].revents & (POLLIN | POLLERR | POLLHUP)) == 0) {
            continue;
        }
        while (!accepting_stop_.load()) {
            struct sockaddr_storage peer;
            socklen_t peer_len = sizeof(peer);
            const int fd = accept(listen_fd_,
                                  reinterpret_cast<struct sockaddr *>(&peer),
                                  &peer_len);
            if (fd < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                break;
            }
            if (set_nonblocking_cloexec(fd) != 0) {
                close(fd);
                continue;
            }
            const bool tcp = is_tcp_;
            if (tcp) {
                (void)set_tcp_nodelay(fd);
            }
            set_nosigpipe(fd);
            const uint64_t conn_id = next_connection_id_.fetch_add(1) + 1;
            const uint64_t epoch = conn_id;
            const uint8_t arm =
                all_greedy_ ||
                        greedy_connection(conn_id, greedy_worker_fraction_)
                    ? static_cast<uint8_t>(RL6_ARM_GREEDY)
                    : static_cast<uint8_t>(RL6_ARM_CONTROL);
            if (shards_.empty()) {
                close(fd);
                continue;
            }
            const uint32_t shard_index =
                next_shard % static_cast<uint32_t>(shards_.size());
            ++next_shard;
            stat_connections_accepted_.fetch_add(1, std::memory_order_relaxed);
            shards_[shard_index]->push_accept(fd, conn_id, epoch, arm, tcp);
        }
    }
}

void Gateway::enqueue_decode_task(DecodeTask &&task) {
    if (num_decode_workers_ <= 0) {
        process_decode_task(std::move(task));
        return;
    }
    {
        std::lock_guard<std::mutex> lock(decode_mu_);
        decode_queue_.push_back(std::move(task));
    }
    decode_cv_.notify_one();
}

void Gateway::decode_loop() {
    while (true) {
        DecodeTask task;
        {
            std::unique_lock<std::mutex> lock(decode_mu_);
            decode_cv_.wait(lock, [this] {
                return !decode_queue_.empty() || decode_stop_;
            });
            if (decode_queue_.empty()) {
                if (decode_stop_) {
                    return;
                }
                continue;
            }
            task = std::move(decode_queue_.front());
            decode_queue_.pop_front();
        }
        process_decode_task(std::move(task));
    }
}

void Gateway::process_decode_task(DecodeTask &&task) {
    IoShard *shard = this->shard(task.source_shard);
    if (shard == nullptr) {
        return;
    }
    const uint64_t decode_start = monotonic_ns();
    auto row_buf = std::make_shared<std::vector<uint8_t>>();
    CompactDecodeOutcome outcome;
    const int32_t status = decode_one_compact_into_vector(
        task.frame.data(), task.frame.size(), decode_params(), *row_buf, outcome);
    const uint64_t decode_end = monotonic_ns();
    if (decode_end >= decode_start) {
        add_decode_us((decode_end - decode_start) / 1000ULL);
    }
    if (status != kCompactOk) {
        if (status == kCompactErrUnknownText ||
            status == kCompactErrPythonFallback) {
            stat_unknown_text_fallback();
            stat_refused_unknown_text();
            shard->push_status_response(task.connection_id,
                                        task.connection_epoch,
                                        kReceiptNotStarted, 0, 0);
        } else {
            stat_protocol_error();
            stat_refused_protocol();
            shard->push_status_response(task.connection_id,
                                        task.connection_epoch,
                                        kReceiptEnvCrash, 0, 0);
        }
        notify_drain();
        return;
    }
    stat_observed_shape(outcome.entities, outcome.actions);
    int32_t padded_scene = static_cast<int32_t>(outcome.entities);
    int32_t padded_action = static_cast<int32_t>(outcome.actions);
    if (scheduler_ != nullptr) {
        scheduler_->bucket_shape(outcome.entities, outcome.actions,
                                 padded_scene, padded_action);
    }
    const bool entities_oversize =
        max_scene_ > 0 &&
        (static_cast<int32_t>(outcome.entities) > max_scene_ ||
         padded_scene > max_scene_);
    const bool actions_oversize =
        max_action_ > 0 &&
        (static_cast<int32_t>(outcome.actions) > max_action_ ||
         padded_action > max_action_);
    if (entities_oversize || actions_oversize) {
        stat_refused_oversize(entities_oversize, actions_oversize);
        const std::string detail = make_oversize_detail(
            outcome.entities, outcome.actions, max_scene_, max_action_,
            padded_scene, padded_action, entities_oversize, actions_oversize);
        shard->push_status_response(task.connection_id,
                                    task.connection_epoch,
                                    kReceiptEnvCrash, 0, 0, true, detail);
        notify_drain();
        return;
    }
    constexpr uint64_t kMaxHeapBufferedRows = 2000000ULL;
    if ((arena_ != nullptr && arena_->consumer_backpressured()) ||
        (episodes_ != nullptr &&
         episodes_->buffered_rows() >= kMaxHeapBufferedRows)) {
        stat_refused_backpressure();
        shard->push_status_response(task.connection_id,
                                    task.connection_epoch,
                                    kReceiptNotStarted, 0, 0);
        notify_drain();
        return;
    }
    const uint64_t receipt_id = next_receipt_id();
    Rl6RowMeta meta{};
    std::memcpy(&meta, row_buf->data(), sizeof(Rl6RowMeta));
    meta.receipt_id = receipt_id;
    meta.connection_epoch = task.connection_epoch;
    meta.control_token = task.control_token;
    meta.snapshot_id = task.snapshot_id;
    meta.generation = 0; /* stamped sequentially on SHM chunk publish */
    meta.source_shard = task.source_shard;
    meta.arm = task.arm;
    meta.policy_version = 0;
    meta.step_index = 0;
    meta.step_fraction = step_budget_ == 0 ? 0.0f :
        static_cast<float>(task.pending_step) / static_cast<float>(step_budget_);
    meta.episode_key = 0;
    meta.flags = 0;
    meta.weight = 0.0f;
    compact_store_meta(row_buf->data(), meta);
    const Rl6CompactLayout layout =
        rl6_compact_layout(outcome.entities, outcome.actions);
    uint32_t prefix_crc = 0xFFFFFFFFU;
    if (layout.off_outcome_probs <= layout.payload_bytes) {
        prefix_crc = crc32_ieee_update(
            0xFFFFFFFFU,
            row_buf->data() + sizeof(Rl6RowMeta),
            layout.off_outcome_probs);
    }

    SchedulerRow row;
    row.receipt_id = receipt_id;
    row.total_row_bytes = static_cast<uint32_t>(row_buf->size());
    row.row_bytes = std::move(row_buf);
    row.entity_count = outcome.entities;
    row.action_count = outcome.actions;
    row.connection_id = task.connection_id;
    row.connection_epoch = task.connection_epoch;
    row.control_token = task.control_token;
    row.snapshot_id = task.snapshot_id;
    row.arm = task.arm;
    row.source_shard = task.source_shard;
    row.prefix_crc32 = prefix_crc;
    row.pending_step = task.pending_step;
    row.received_ns = task.received_ns;
    row.enqueue_ns = monotonic_ns();
    const int32_t add_status = scheduler_->add_row(row);
    if (add_status != 0) {
        stat_refused_scheduler();
        shard->push_status_response(task.connection_id,
                                    task.connection_epoch,
                                    kReceiptNotStarted, 0, 0);
    }
    notify_drain();
}

uint64_t Gateway::pending_total() const {
    uint64_t total = 0;
    for (const auto &shard : shards_) {
        if (shard) {
            total += shard->pending_count();
        }
    }
    return total;
}

size_t Gateway::decode_queue_size() {
    std::lock_guard<std::mutex> lock(decode_mu_);
    return decode_queue_.size();
}

std::unique_ptr<Gateway> Gateway::create(const Rl6GatewayConfig &cfg,
                                         int32_t num_staging_slots,
                                         const Rl6DenseBatchPtrs *slots,
                                         int32_t max_rows,
                                         int32_t max_scene,
                                         int32_t max_action,
                                         std::string &error) {
    error.clear();
    if (num_staging_slots < 1 ||
        num_staging_slots > static_cast<int32_t>(RL6_MAX_STAGING_SLOTS)) {
        error = "rl6_invalid_num_staging_slots";
        return nullptr;
    }
    if (slots == nullptr) {
        error = "rl6_staging_slots_required";
        return nullptr;
    }
    if (max_rows <= 0 || max_scene <= 0 || max_action <= 0) {
        error = "rl6_invalid_staging_shape";
        return nullptr;
    }
    for (int32_t i = 0; i < num_staging_slots; ++i) {
        const Rl6DenseBatchPtrs &s = slots[i];
        if (s.entity_kind == nullptr || s.entity_def == nullptr ||
            s.entity_aux_def == nullptr ||
            s.entity_zone == nullptr || s.entity_flags == nullptr ||
            s.entity_nums == nullptr || s.entity_num_mask == nullptr ||
            s.scene_valid == nullptr || s.entity_pos == nullptr ||
            s.pos_mask == nullptr || s.global_nums == nullptr ||
            s.global_mask == nullptr || s.action_kind == nullptr ||
            s.action_src_idx == nullptr || s.action_dst_idx == nullptr ||
            s.action_nums == nullptr || s.action_num_mask == nullptr ||
            s.action_valid == nullptr || s.floor == nullptr ||
            s.bosses_cleared == nullptr || s.ascension == nullptr ||
            s.step_fraction == nullptr) {
            error = "rl6_staging_slot_null_pointer";
            return nullptr;
        }
    }
    if (cfg.shm_name == nullptr || cfg.shm_name[0] == '\0') {
        error = "rl6_shm_name_required";
        return nullptr;
    }
    const bool has_unix = cfg.unix_path != nullptr && cfg.unix_path[0] != '\0';
    const bool has_tcp = cfg.bind_host != nullptr && cfg.bind_host[0] != '\0';
    if (!has_unix && !has_tcp) {
        error = "rl6_bind_endpoint_required";
        return nullptr;
    }
    if (cfg.greedy_worker_fraction < 0.0 ||
        cfg.greedy_worker_fraction > 1.0 ||
        !std::isfinite(cfg.greedy_worker_fraction)) {
        error = "rl6_greedy_worker_fraction_must_be_in_0_1";
        return nullptr;
    }
    const double temperature =
        cfg.temperature == 0.0 ? 1.0 : cfg.temperature;
    if (temperature < 0.0 || !std::isfinite(temperature)) {
        error = "rl6_temperature_must_be_positive_finite";
        return nullptr;
    }
    std::unique_ptr<Gateway> gateway(new Gateway());
    static_assert(offsetof(Rl6GatewayConfig, step_budget) == 204 &&
                  offsetof(Rl6GatewayConfig, episode_log_path) == 208 &&
                  sizeof(Rl6GatewayConfig) == 216, "gateway config ABI");
    if (cfg.step_budget > 1000000) {
        error = "rl6_invalid_step_budget";
        return nullptr;
    }
    gateway->step_budget_ = cfg.step_budget;
    gateway->raw_config_ = cfg;
    gateway->bind_host_ = has_tcp ? cfg.bind_host : "";
    gateway->requested_port_ = cfg.bind_port;
    gateway->unix_path_ = has_unix ? cfg.unix_path : "";
    gateway->is_unix_ = has_unix;
    gateway->is_tcp_ = !has_unix;
    gateway->shm_name_ = cfg.shm_name;
    gateway->page_prefix_ =
        (cfg.page_prefix != nullptr && cfg.page_prefix[0] != '\0')
            ? cfg.page_prefix
            : "rl6";
    gateway->episode_log_path_ =
        cfg.episode_log_path != nullptr ? cfg.episode_log_path : "";
    gateway->num_staging_slots_ = num_staging_slots;
    gateway->max_rows_ = max_rows;
    gateway->max_scene_ = max_scene;
    gateway->max_action_ = max_action;
    gateway->slots_.assign(slots, slots + num_staging_slots);
    gateway->num_io_shards_ = cfg.num_io_shards > 0 ? cfg.num_io_shards : 8;
    if (gateway->num_io_shards_ > static_cast<int32_t>(RL6_MAX_SHARDS)) {
        gateway->num_io_shards_ = static_cast<int32_t>(RL6_MAX_SHARDS);
    }
    gateway->num_decode_workers_ =
        cfg.num_decode_workers > 0 ? cfg.num_decode_workers : 0;
    gateway->max_batch_rows_ = cfg.max_batch_rows > 0 ? cfg.max_batch_rows : 256;
    gateway->episode_chunk_steps_ =
        cfg.episode_chunk_steps > 0 ? cfg.episode_chunk_steps : 32;
    if (gateway->episode_chunk_steps_ >
        static_cast<int32_t>(RL6_MAX_CHUNK_ROWS)) {
        gateway->episode_chunk_steps_ =
            static_cast<int32_t>(RL6_MAX_CHUNK_ROWS);
    }
    gateway->audit_sample_modulus_ =
        cfg.audit_sample_modulus > 0 ? cfg.audit_sample_modulus : 0;
    gateway->max_policy_lag_ = cfg.max_policy_lag > 0 ? cfg.max_policy_lag : 6;
    gateway->verify_crc_ = cfg.verify_crc != 0 ? 1 : 0;
    gateway->verify_digests_ = cfg.verify_digests != 0 ? 1 : 0;
    gateway->greedy_worker_fraction_ = cfg.greedy_worker_fraction;
    gateway->all_greedy_ = cfg.all_greedy != 0;
    gateway->sampling_seed_ = cfg.sampling_seed;

    uint64_t schema_hash = cfg.schema_hash_u64;
    if (schema_hash == 0) {
        schema_hash = kP1v3DefaultSchemaHash;
    }
    gateway->raw_config_.schema_hash_u64 = schema_hash;

    gateway->namespace_sizes_.assign(16, 0);
    gateway->has_vocab_ = false;
    gateway->vocab_field_count_ = 0;
    if (cfg.vocab_field_count > 0 && cfg.vocab_field_paths != nullptr &&
        cfg.vocab_namespace_sizes != nullptr) {
        for (int i = 0; i < 16; ++i) {
            gateway->namespace_sizes_[static_cast<size_t>(i)] =
                cfg.vocab_namespace_sizes[i];
        }
        gateway->vocab_field_count_ = cfg.vocab_field_count;
        gateway->field_path_strings_.reserve(
            static_cast<size_t>(cfg.vocab_field_count));
        for (int32_t i = 0; i < cfg.vocab_field_count; ++i) {
            const char *path = cfg.vocab_field_paths[i];
            gateway->field_path_strings_.push_back(path != nullptr ? path : "");
        }
        gateway->field_path_ptrs_.reserve(
            gateway->field_path_strings_.size());
        for (const std::string &path : gateway->field_path_strings_) {
            gateway->field_path_ptrs_.push_back(path.c_str());
        }
        gateway->has_vocab_ = true;
    }
    if (cfg.reward_table_11x53 != nullptr) {
        gateway->reward_table_floats_.assign(
            cfg.reward_table_11x53,
            cfg.reward_table_11x53 + 11 * RL6_OUTCOME_CLASSES);
    }

    std::string arena_error;
    if (!ShmArena::create(
            gateway->shm_name_,
            cfg.shm_arena_bytes,
            cfg.chunk_ring_capacity,
            schema_hash,
            cfg.encoder_sha_u64,
            cfg.vocab_version_token,
            gateway->max_policy_lag_,
            gateway->arena_,
            arena_error)) {
        error = arena_error;
        return nullptr;
    }
    gateway->scorer_ = std::make_unique<Scorer>(
        gateway->sampling_seed_, temperature,
        gateway->reward_table_floats_.empty()
            ? nullptr
            : gateway->reward_table_floats_.data());
    gateway->episodes_ = std::make_unique<EpisodeState>(
        gateway->arena_.get(), gateway->scorer_.get(),
        gateway->episode_chunk_steps_, gateway->page_prefix_,
        gateway->greedy_worker_fraction_, gateway->audit_sample_modulus_,
        gateway->episode_log_path_);
    SchedulerConfig scheduler_config;
    scheduler_config.max_batch_rows = gateway->max_batch_rows_;
    scheduler_config.hot_target_rows = cfg.hot_target_rows > 0
                                            ? cfg.hot_target_rows
                                            : 192;
    scheduler_config.hot_max_wait_ms =
        cfg.hot_max_wait_ms >= 0.0 ? cfg.hot_max_wait_ms : 2.5;
    scheduler_config.cold_max_wait_ms =
        cfg.cold_max_wait_ms >= 0.0 ? cfg.cold_max_wait_ms : 5.0;
    scheduler_config.action_bucket_8 = cfg.action_bucket_8 != 0 ? 1 : 0;
    scheduler_config.max_rows = max_rows;
    scheduler_config.max_scene = max_scene;
    scheduler_config.max_action = max_action;
    scheduler_config.num_slots = num_staging_slots;
    gateway->scheduler_ = std::make_unique<BatchScheduler>(
        gateway->arena_.get(), gateway->slots_.data(), num_staging_slots,
        scheduler_config);
    for (int32_t i = 0; i < gateway->num_io_shards_; ++i) {
        auto shard = std::make_unique<IoShard>(gateway.get(),
                                               static_cast<uint32_t>(i));
        std::string shard_error;
        if (!shard->init(shard_error)) {
            error = shard_error;
            return nullptr;
        }
        gateway->shards_.push_back(std::move(shard));
    }
    if (!gateway->setup_listener(error)) {
        return nullptr;
    }
    return gateway;
}

int32_t Gateway::start() {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (stopped_.load()) {
        return -1;
    }
    if (started_.load()) {
        return 0;
    }
    arena_->set_state(RL6_REGION_RUNNING);
    if (num_decode_workers_ > 0) {
        {
            std::lock_guard<std::mutex> dlock(decode_mu_);
            decode_stop_ = false;
        }
        for (int32_t i = 0; i < num_decode_workers_; ++i) {
            decode_threads_.emplace_back(&Gateway::decode_loop, this);
        }
    }
    for (auto &shard : shards_) {
        shard->start();
    }
    accepting_stop_.store(false);
    accept_thread_ = std::thread(&Gateway::accept_loop, this);
    started_.store(true);
    return 0;
}

void Gateway::set_policy_version(uint64_t version) {
    if (arena_) {
        arena_->set_policy_version(version);
    }
}

int32_t Gateway::poll_batch(int32_t timeout_ms, Rl6ReadyBatch &out) {
    if (!started_.load() || stopped_.load()) {
        return -2;
    }
    Rl6ReadyBatch batch;
    std::vector<SchedulerRow> rows;
    uint64_t dispatch_ns = 0;
    const int32_t rc = scheduler_->poll_ready_batch(
        timeout_ms, batch, rows, &dispatch_ns);
    if (rc != 1) {
        return rc < 0 ? rc : 0;
    }
    ActiveBatch active;
    active.batch = batch;
    active.dispatch_ns = dispatch_ns;
    active.rows = std::move(rows);
    {
        std::lock_guard<std::mutex> lock(batch_mu_);
        active_batches_[batch.batch_id] = std::move(active);
    }
    active_batch_count_.fetch_add(1);
    out = batch;
    return 1;
}

int32_t Gateway::complete_batch(uint64_t batch_id,
                                const float *scores,
                                const float *outcome_logits,
                                const float *hp,
                                int32_t action_stride) {
    if (scores == nullptr || outcome_logits == nullptr || hp == nullptr) {
        return -1;
    }
    ActiveBatch active;
    {
        std::lock_guard<std::mutex> lock(batch_mu_);
        auto it = active_batches_.find(batch_id);
        if (it == active_batches_.end()) {
            return -3;
        }
        active = std::move(it->second);
        active_batches_.erase(it);
    }
    const int32_t stride =
        action_stride > 0 ? action_stride : active.batch.action_len;
    const int32_t action_len = active.batch.action_len;
    const int32_t valid_rows = active.batch.valid_rows;
    const uint64_t complete_start = monotonic_ns();
    if (active.dispatch_ns != 0 && complete_start >= active.dispatch_ns) {
        add_gpu_wait_us((complete_start - active.dispatch_ns) / 1000ULL);
    }
    auto fail_all_rows = [&](uint8_t status) {
        for (const SchedulerRow &row : active.rows) {
            IoShard *shard = this->shard(row.source_shard);
            if (shard != nullptr) {
                shard->push_status_response(row.connection_id,
                                            row.connection_epoch,
                                            status, 0, 0);
            }
            stat_refused_scorer();
        }
    };
    if (stride < action_len) {
        fail_all_rows(kReceiptEnvCrash);
        scheduler_->release_slot(active.batch.slot_index);
        active_batch_count_.fetch_sub(1);
        notify_drain();
        return -2;
    }
    const size_t num_shards = shards_.size();
    std::vector<std::vector<PendingReceipt>> shard_pending(num_shards);
    std::vector<std::vector<IoShard::ResponseTask>> shard_responses(num_shards);
    std::vector<std::vector<uint64_t>> shard_received_ns(num_shards);
    uint64_t batch_refused = 0;
    const uint64_t score_loop_start = monotonic_ns();
    for (int32_t r = 0; r < valid_rows; ++r) {
        const SchedulerRow &row = active.rows[static_cast<size_t>(r)];
        const uint32_t sidx = row.source_shard;
        uint8_t *row_data =
            (row.row_bytes && row.row_bytes->size() >= row.total_row_bytes)
                ? row.row_bytes->data()
                : nullptr;
        CompactRowView view;
        if (row_data == nullptr ||
            !compact_row_view(row_data, row.total_row_bytes, view)) {
            if (sidx < num_shards) {
                IoShard::ResponseTask resp;
                resp.conn_id = row.connection_id;
                resp.epoch = row.connection_epoch;
                dhr1_encode_response(resp.bytes, kReceiptEnvCrash, 0, 0);
                shard_responses[sidx].push_back(resp);
            }
            ++batch_refused;
            continue;
        }
        ScoreRowRequest request;
        request.scores = scores + static_cast<size_t>(r) * stride;
        request.outcome_logits =
            outcome_logits + static_cast<size_t>(r) * RL6_OUTCOME_CLASSES;
        request.score_stride = stride;
        request.action_len = action_len;
        request.action_valid =
            row_data + sizeof(Rl6RowMeta) + view.layout.off_action_valid;
        request.valid_len = view.meta.action_count;
        request.hp = hp[r];
        request.ascension = view.meta.ascension;
        request.arm = view.meta.arm;
        request.receipt_id = row.receipt_id;
        request.policy_version = active.batch.policy_version;
        request.catalog_len = view.meta.catalog_len;
        ScoreRowResult result;
        scorer_->score(request, result);
        if (result.status != 0) {
            ++batch_refused;
            if (sidx < num_shards) {
                IoShard::ResponseTask resp;
                resp.conn_id = row.connection_id;
                resp.epoch = row.connection_epoch;
                dhr1_encode_response(resp.bytes, kReceiptNotStarted, 0, 0);
                shard_responses[sidx].push_back(resp);
            }
            continue;
        }
        Rl6RowMeta meta = view.meta;
        meta.action_index = result.action_index;
        meta.old_logp = result.old_logp;
        meta.value = result.value;
        meta.hp_target = result.hp;
        meta.policy_version = active.batch.policy_version;
        meta.receipt_id = row.receipt_id;
        meta.catalog_len = view.meta.catalog_len;
        meta.flags = static_cast<uint8_t>(
            meta.flags | RL6_ROW_FLAG_HAS_OUTCOME |
            (meta.arm == RL6_ARM_GREEDY ? RL6_ROW_FLAG_GREEDY : 0));
        write_outcome_probs(row_data, view, result.outcome_probs);
        meta.payload_crc32 = crc32_ieee_update(
            row.prefix_crc32,
            row_data + sizeof(Rl6RowMeta) + view.layout.off_outcome_probs,
            view.layout.payload_bytes - view.layout.off_outcome_probs) ^ 0xFFFFFFFFU;
        compact_store_meta(row_data, meta);

        if (sidx >= num_shards) {
            continue;
        }
        PendingReceipt pending;
        pending.receipt_id = row.receipt_id;
        pending.row_bytes = row.row_bytes;
        pending.total_row_bytes = row.total_row_bytes;
        pending.connection_id = row.connection_id;
        pending.connection_epoch = row.connection_epoch;
        pending.control_token = row.control_token;
        pending.snapshot_id = row.snapshot_id;
        pending.pending_step = row.pending_step;
        pending.arm = row.arm;
        pending.action_index = static_cast<uint16_t>(result.action_index);
        pending.policy_version = active.batch.policy_version;
        shard_pending[sidx].push_back(pending);
        shard_received_ns[sidx].push_back(row.received_ns);
    }
    const uint64_t reply_now = monotonic_ns();
    if (reply_now >= score_loop_start) {
        add_score_reply_us((reply_now - score_loop_start) / 1000ULL);
    }
    if (batch_refused > 0) {
        stat_refused_scorer(batch_refused);
    }
    uint64_t batch_delivered = 0;
    uint64_t batch_frame_to_write_us = 0;
    uint64_t batch_max_ftw_us = 0;
    std::vector<uint8_t> accepted;
    for (size_t s = 0; s < num_shards; ++s) {
        auto &pend = shard_pending[s];
        auto &resps = shard_responses[s];
        if (!pend.empty()) {
            for (PendingReceipt &p : pend) {
                p.created_ns = reply_now;
                p.reply_ns = reply_now;
            }
            shards_[s]->add_pending_batch_if_active(pend, accepted);
            resps.reserve(resps.size() + pend.size());
            for (size_t i = 0; i < pend.size(); ++i) {
                if (!accepted[i]) {
                    continue;
                }
                IoShard::ResponseTask resp;
                resp.conn_id = pend[i].connection_id;
                resp.epoch = pend[i].connection_epoch;
                dhr1_encode_response(resp.bytes, kReceiptDelivered,
                                     pend[i].action_index, pend[i].receipt_id);
                resps.push_back(resp);
                ++batch_delivered;
                const uint64_t rec_ns = shard_received_ns[s][i];
                if (reply_now >= rec_ns) {
                    const uint64_t us = (reply_now - rec_ns) / 1000ULL;
                    batch_frame_to_write_us += us;
                    if (us > batch_max_ftw_us) {
                        batch_max_ftw_us = us;
                    }
                }
            }
        }
        if (!resps.empty()) {
            shards_[s]->push_status_responses(std::move(resps));
        }
    }
    if (batch_delivered > 0) {
        stat_decides_delivered_.fetch_add(batch_delivered,
                                          std::memory_order_relaxed);
        stat_sum_frame_to_write_us_.fetch_add(batch_frame_to_write_us,
                                              std::memory_order_relaxed);
        uint64_t prev =
            stat_max_frame_to_write_us_.load(std::memory_order_relaxed);
        while (batch_max_ftw_us > prev &&
               !stat_max_frame_to_write_us_.compare_exchange_weak(
                   prev, batch_max_ftw_us, std::memory_order_relaxed)) {
        }
    }
    (void)complete_start;
    scheduler_->release_slot(active.batch.slot_index);
    active_batch_count_.fetch_sub(1);
    stat_batches_completed_.fetch_add(1, std::memory_order_relaxed);
    notify_drain();
    return 0;
}

int32_t Gateway::fail_batch(uint64_t batch_id, const char *reason) {
    (void)reason;
    ActiveBatch active;
    {
        std::lock_guard<std::mutex> lock(batch_mu_);
        auto it = active_batches_.find(batch_id);
        if (it == active_batches_.end()) {
            return -3;
        }
        active = std::move(it->second);
        active_batches_.erase(it);
    }
    for (const SchedulerRow &row : active.rows) {
        IoShard *shard = this->shard(row.source_shard);
        if (shard != nullptr) {
            shard->push_status_response(row.connection_id,
                                        row.connection_epoch,
                                        kReceiptEnvCrash, 0, 0);
        }
        stat_refused_scorer();
    }
    scheduler_->release_slot(active.batch.slot_index);
    active_batch_count_.fetch_sub(1);
    notify_drain();
    return 0;
}

void Gateway::get_stats(Rl6GatewayStats &out) const {
    std::memset(&out, 0, sizeof(out));
    out.connections_accepted =
        stat_connections_accepted_.load(std::memory_order_relaxed);
    out.connections_active =
        stat_connections_active_.load(std::memory_order_relaxed);
    out.decides_received =
        stat_decides_received_.load(std::memory_order_relaxed);
    out.decides_delivered =
        stat_decides_delivered_.load(std::memory_order_relaxed);
    out.decides_refused =
        stat_decides_refused_.load(std::memory_order_relaxed);
    out.refused_protocol =
        stat_refused_protocol_.load(std::memory_order_relaxed);
    out.refused_unknown_text =
        stat_refused_unknown_text_.load(std::memory_order_relaxed);
    out.refused_oversize =
        stat_refused_oversize_.load(std::memory_order_relaxed);
    out.refused_backpressure =
        stat_refused_backpressure_.load(std::memory_order_relaxed);
    out.refused_scheduler =
        stat_refused_scheduler_.load(std::memory_order_relaxed);
    out.refused_scorer =
        stat_refused_scorer_.load(std::memory_order_relaxed);
    out.refused_oversize_entities =
        stat_refused_oversize_entities_.load(std::memory_order_relaxed);
    out.refused_oversize_actions =
        stat_refused_oversize_actions_.load(std::memory_order_relaxed);
    out.max_entity_count =
        stat_max_entity_count_.load(std::memory_order_relaxed);
    out.max_action_count =
        stat_max_action_count_.load(std::memory_order_relaxed);
    out.protocol_errors =
        stat_protocol_errors_.load(std::memory_order_relaxed);
    out.unknown_text_fallbacks =
        stat_unknown_text_fallbacks_.load(std::memory_order_relaxed);
    out.commit_acks_received =
        stat_commit_acks_received_.load(std::memory_order_relaxed);
    out.commit_acks_delivered =
        stat_commit_acks_delivered_.load(std::memory_order_relaxed);
    out.commit_acks_rejected =
        stat_commit_acks_rejected_.load(std::memory_order_relaxed);
    out.trained_commits_acked =
        stat_trained_commits_acked_.load(std::memory_order_relaxed);
    out.greedy_commits_acked =
        stat_greedy_commits_acked_.load(std::memory_order_relaxed);
    out.batches_completed =
        stat_batches_completed_.load(std::memory_order_relaxed);
    out.sum_decode_us = stat_sum_decode_us_.load(std::memory_order_relaxed);
    out.sum_commit_ack_us =
        stat_sum_commit_ack_us_.load(std::memory_order_relaxed);
    out.sum_reply_to_ack_us =
        stat_sum_reply_to_ack_us_.load(std::memory_order_relaxed);
    out.timeline_reply_to_ack_count =
        stat_timeline_reply_to_ack_count_.load(std::memory_order_relaxed);
    out.sum_ack_to_next_decide_us =
        stat_sum_ack_to_next_decide_us_.load(std::memory_order_relaxed);
    out.timeline_ack_to_decide_count =
        stat_timeline_ack_to_decide_count_.load(std::memory_order_relaxed);
    out.sum_score_reply_us =
        stat_sum_score_reply_us_.load(std::memory_order_relaxed);
    out.sum_gpu_wait_us =
        stat_sum_gpu_wait_us_.load(std::memory_order_relaxed);
    out.sum_frame_to_write_us =
        stat_sum_frame_to_write_us_.load(std::memory_order_relaxed);
    out.max_frame_to_write_us =
        stat_max_frame_to_write_us_.load(std::memory_order_relaxed);
    if (arena_) {
        out.policy_version = arena_->policy_version();
        out.backpressure_events = arena_->backpressure_events();
        out.arena_bytes_used = arena_->arena_bytes_used();
        out.arena_bytes_capacity = arena_->arena_bytes();
    }
    if (episodes_) {
        out.chunks_published = episodes_->chunks_published();
        out.chunk_rows_published = episodes_->chunk_rows_published();
        out.unanchored_tail_rows_dropped =
            episodes_->unanchored_tail_rows_dropped();
        out.episode_gaps = episodes_->episode_gaps();
        out.episode_log_rows = episodes_->episode_log_rows();
        out.audit_chunks_emitted = episodes_->audit_chunks_emitted();
    }
    if (scheduler_) {
        const SchedulerStats scheduler_stats = scheduler_->stats();
        out.batches_dispatched = scheduler_stats.batches_dispatched;
        out.total_valid_rows_forwarded = scheduler_stats.total_valid_rows;
        out.total_padded_rows_forwarded = scheduler_stats.total_padded_rows;
        out.sum_queue_wait_us = scheduler_stats.sum_queue_wait_us;
        out.sum_gather_us = scheduler_stats.sum_gather_us;
        for (size_t i = 0; i < RL6_MAX_BUCKETS; ++i) {
            out.bucket_batch_counts[i] = scheduler_stats.bucket_batch_counts[i];
            out.bucket_row_counts[i] = scheduler_stats.bucket_row_counts[i];
        }
    }
}

int32_t Gateway::drain_and_stop(int32_t drain_timeout_ms) {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (stopped_.load()) {
        return 0;
    }
    drain_started_.store(true, std::memory_order_release);
    if (arena_) {
        arena_->begin_drain();
    }
    if (!started_.load()) {
        if (episodes_) {
            episodes_->flush_all();
            episodes_->flush_log();
        }
        close_listener();
        stopped_.store(true);
        return 0;
    }
    accepting_stop_.store(true);
    if (accept_pipe_[1] >= 0) {
        const uint8_t byte = 1;
        const ssize_t ignored = write(accept_pipe_[1], &byte, 1);
        (void)ignored;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    close_listener();
    if (scheduler_) {
        scheduler_->set_drain(true);
    }
    if (drain_timeout_ms > 0) {
        const auto deadline =
            std::chrono::steady_clock::now() +
            std::chrono::milliseconds(drain_timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            const bool idle = pending_total() == 0 &&
                              (scheduler_ ? scheduler_->pending_rows() == 0
                                          : true) &&
                              active_batch_count_.load() == 0 &&
                              decode_queue_size() == 0;
            if (idle) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    {
        std::lock_guard<std::mutex> dlock(decode_mu_);
        decode_stop_ = true;
    }
    decode_cv_.notify_all();
    for (std::thread &thread : decode_threads_) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    decode_threads_.clear();
    for (auto &shard : shards_) {
        if (shard) {
            shard->request_stop();
        }
    }
    for (auto &shard : shards_) {
        if (shard) {
            shard->join();
        }
    }
    if (episodes_) {
        episodes_->flush_all();
        episodes_->flush_log();
    }
    if (scheduler_) {
        scheduler_->set_stopping(true);
        scheduler_->clear();
        scheduler_->notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(batch_mu_);
        for (auto &entry : active_batches_) {
            scheduler_->release_slot(entry.second.batch.slot_index);
        }
        active_batches_.clear();
        active_batch_count_.store(0);
    }
    stopped_.store(true);
    return 0;
}

} /* namespace rl6 */
