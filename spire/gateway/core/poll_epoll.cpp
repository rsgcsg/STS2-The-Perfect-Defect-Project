#include "poll_backend.hpp"

#include <cerrno>
#include <cstring>

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

namespace rl6 {

namespace {

uint32_t to_epoll_events(uint32_t events) {
    uint32_t out = 0;
    if ((events & kPollRead) != 0) {
        out |= EPOLLIN | EPOLLRDHUP;
    }
    if ((events & kPollWrite) != 0) {
        out |= EPOLLOUT;
    }
    return out;
}

class EpollBackend final : public PollBackend {
public:
    ~EpollBackend() override { close_backend(); }

    bool init(std::string &error) override {
        epfd_ = epoll_create1(EPOLL_CLOEXEC);
        if (epfd_ < 0) {
            error = std::string("rl6_epoll_create_failed:") +
                    std::strerror(errno);
            return false;
        }
        wake_fd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (wake_fd_ < 0) {
            error = std::string("rl6_eventfd_failed:") +
                    std::strerror(errno);
            close_backend();
            return false;
        }
        struct epoll_event ev;
        std::memset(&ev, 0, sizeof(ev));
        ev.events = EPOLLIN;
        ev.data.fd = wake_fd_;
        if (epoll_ctl(epfd_, EPOLL_CTL_ADD, wake_fd_, &ev) != 0) {
            error = std::string("rl6_epoll_add_wake_failed:") +
                    std::strerror(errno);
            close_backend();
            return false;
        }
        return true;
    }

    int add(int fd, uint32_t events) override {
        struct epoll_event ev;
        std::memset(&ev, 0, sizeof(ev));
        ev.events = to_epoll_events(events);
        ev.data.fd = fd;
        if (epoll_ctl(epfd_, EPOLL_CTL_ADD, fd, &ev) != 0) {
            if (errno == EEXIST) {
                return epoll_ctl(epfd_, EPOLL_CTL_MOD, fd, &ev);
            }
            return -1;
        }
        return 0;
    }

    int mod(int fd, uint32_t events) override {
        struct epoll_event ev;
        std::memset(&ev, 0, sizeof(ev));
        ev.events = to_epoll_events(events);
        ev.data.fd = fd;
        if (epoll_ctl(epfd_, EPOLL_CTL_MOD, fd, &ev) != 0) {
            if (errno == ENOENT) {
                return epoll_ctl(epfd_, EPOLL_CTL_ADD, fd, &ev);
            }
            return -1;
        }
        return 0;
    }

    int del(int fd) override {
        if (epoll_ctl(epfd_, EPOLL_CTL_DEL, fd, nullptr) != 0 &&
            errno != ENOENT) {
            return -1;
        }
        return 0;
    }

    int wait(PollEvent *events, int max_events, int timeout_ms) override {
        if (events == nullptr || max_events <= 0) {
            return 0;
        }
        const int capacity = max_events < 256 ? max_events : 256;
        struct epoll_event raw[256];
        const int result = epoll_wait(epfd_, raw, capacity, timeout_ms);
        if (result < 0) {
            if (errno == EINTR) {
                return 0;
            }
            return -1;
        }
        int out_count = 0;
        for (int i = 0; i < result; ++i) {
            const struct epoll_event &ev = raw[i];
            if (ev.data.fd == wake_fd_) {
                uint64_t value = 0;
                while (read(wake_fd_, &value, sizeof(value)) > 0) {
                    /* drain eventfd counter */
                }
                events[out_count].fd = -1;
                events[out_count].events = kPollWake;
                ++out_count;
                continue;
            }
            uint32_t flags = 0;
            if ((ev.events & (EPOLLIN | EPOLLRDHUP)) != 0) {
                flags |= kPollRead;
            }
            if ((ev.events & EPOLLOUT) != 0) {
                flags |= kPollWrite;
            }
            if ((ev.events & EPOLLERR) != 0) {
                flags |= kPollError;
            }
            if ((ev.events & (EPOLLHUP | EPOLLRDHUP)) != 0) {
                flags |= kPollHup;
            }
            events[out_count].fd = ev.data.fd;
            events[out_count].events = flags;
            ++out_count;
        }
        return out_count;
    }

    void wake() override {
        if (wake_fd_ < 0) {
            return;
        }
        const uint64_t one = 1;
        const ssize_t ignored = write(wake_fd_, &one, sizeof(one));
        (void)ignored;
    }

    void close_backend() override {
        if (wake_fd_ >= 0) {
            close(wake_fd_);
            wake_fd_ = -1;
        }
        if (epfd_ >= 0) {
            close(epfd_);
            epfd_ = -1;
        }
    }

private:
    int epfd_ = -1;
    int wake_fd_ = -1;
};

/* Stream socket helpers for the Linux listener path (TCP_NODELAY and
 * SO_REUSEADDR are applied once when the listener/connection is created). */
[[maybe_unused]] int rl6_epoll_prepare_listener(int fd) {
    int one = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0) {
        return -1;
    }
    return 0;
}

[[maybe_unused]] int rl6_epoll_prepare_connection(int fd) {
    int one = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
        return -1;
    }
    return 0;
}

} /* namespace */

std::unique_ptr<PollBackend> PollBackend::create() {
    return std::unique_ptr<PollBackend>(new EpollBackend());
}

} /* namespace rl6 */
