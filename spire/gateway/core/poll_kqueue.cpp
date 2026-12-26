#include "poll_backend.hpp"

#include <cerrno>
#include <cstring>

#include <sys/event.h>
#include <sys/time.h>
#include <unistd.h>

namespace rl6 {

namespace {

constexpr uintptr_t kWakeIdent = 0;

class KqueueBackend final : public PollBackend {
public:
    ~KqueueBackend() override { close_backend(); }

    bool init(std::string &error) override {
        kq_ = kqueue();
        if (kq_ < 0) {
            error = std::string("rl6_kqueue_create_failed:") +
                    std::strerror(errno);
            return false;
        }
        struct kevent change;
        EV_SET(&change, kWakeIdent, EVFILT_USER,
               EV_ADD | EV_CLEAR | EV_ENABLE, 0, 0, nullptr);
        if (kevent(kq_, &change, 1, nullptr, 0, nullptr) != 0) {
            error = std::string("rl6_kqueue_wake_register_failed:") +
                    std::strerror(errno);
            close_backend();
            return false;
        }
        return true;
    }

    int add(int fd, uint32_t events) override {
        struct kevent changes[2];
        int count = 0;
        if ((events & kPollRead) != 0) {
            EV_SET(&changes[count], static_cast<uintptr_t>(fd),
                   EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
            ++count;
        }
        if ((events & kPollWrite) != 0) {
            EV_SET(&changes[count], static_cast<uintptr_t>(fd),
                   EVFILT_WRITE, EV_ADD | EV_ENABLE, 0, 0, nullptr);
            ++count;
        }
        if (count == 0) {
            return 0;
        }
        if (kevent(kq_, changes, count, nullptr, 0, nullptr) != 0) {
            return -1;
        }
        return 0;
    }

    int mod(int fd, uint32_t events) override {
        if ((events & kPollRead) == 0) {
            struct kevent del;
            EV_SET(&del, static_cast<uintptr_t>(fd), EVFILT_READ,
                   EV_DELETE, 0, 0, nullptr);
            (void)kevent(kq_, &del, 1, nullptr, 0, nullptr);
        }
        if ((events & kPollWrite) == 0) {
            struct kevent del;
            EV_SET(&del, static_cast<uintptr_t>(fd), EVFILT_WRITE,
                   EV_DELETE, 0, 0, nullptr);
            (void)kevent(kq_, &del, 1, nullptr, 0, nullptr);
        }
        return add(fd, events);
    }

    int del(int fd) override {
        struct kevent changes[2];
        EV_SET(&changes[0], static_cast<uintptr_t>(fd), EVFILT_READ,
               EV_DELETE, 0, 0, nullptr);
        EV_SET(&changes[1], static_cast<uintptr_t>(fd), EVFILT_WRITE,
               EV_DELETE, 0, 0, nullptr);
        (void)kevent(kq_, changes, 2, nullptr, 0, nullptr);
        return 0;
    }

    int wait(PollEvent *events, int max_events, int timeout_ms) override {
        if (events == nullptr || max_events <= 0) {
            return 0;
        }
        struct timespec timeout;
        struct timespec *timeout_ptr = nullptr;
        if (timeout_ms >= 0) {
            timeout.tv_sec = timeout_ms / 1000;
            timeout.tv_nsec = static_cast<long>(timeout_ms % 1000) * 1000000L;
            timeout_ptr = &timeout;
        }
        const int capacity = max_events < 256 ? max_events : 256;
        struct kevent raw[256];
        const int result = kevent(kq_, nullptr, 0, raw, capacity, timeout_ptr);
        if (result < 0) {
            if (errno == EINTR) {
                return 0;
            }
            return -1;
        }
        int out_count = 0;
        for (int i = 0; i < result; ++i) {
            const struct kevent &ev = raw[i];
            if (ev.filter == EVFILT_USER) {
                events[out_count].fd = -1;
                events[out_count].events = kPollWake;
                ++out_count;
                continue;
            }
            if (ev.filter != EVFILT_READ && ev.filter != EVFILT_WRITE) {
                continue;
            }
            uint32_t flags = 0;
            if (ev.filter == EVFILT_READ) {
                flags |= kPollRead;
            }
            if (ev.filter == EVFILT_WRITE) {
                flags |= kPollWrite;
            }
            if ((ev.flags & EV_EOF) != 0) {
                flags |= kPollHup;
            }
            if ((ev.flags & EV_ERROR) != 0) {
                flags |= kPollError;
            }
            events[out_count].fd = static_cast<int>(ev.ident);
            events[out_count].events = flags;
            ++out_count;
        }
        return out_count;
    }

    void wake() override {
        if (kq_ < 0) {
            return;
        }
        struct kevent trigger;
        EV_SET(&trigger, kWakeIdent, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        (void)kevent(kq_, &trigger, 1, nullptr, 0, nullptr);
    }

    void close_backend() override {
        if (kq_ >= 0) {
            close(kq_);
            kq_ = -1;
        }
    }

private:
    int kq_ = -1;
};

} /* namespace */

std::unique_ptr<PollBackend> PollBackend::create() {
    return std::unique_ptr<PollBackend>(new KqueueBackend());
}

} /* namespace rl6 */
