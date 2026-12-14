#ifndef STPD_RL6_NATIVE_POLL_BACKEND_HPP
#define STPD_RL6_NATIVE_POLL_BACKEND_HPP

#include <cstdint>
#include <memory>
#include <string>

namespace rl6 {

constexpr uint32_t kPollRead = 1U << 0;
constexpr uint32_t kPollWrite = 1U << 1;
constexpr uint32_t kPollError = 1U << 2;
constexpr uint32_t kPollHup = 1U << 3;
constexpr uint32_t kPollWake = 1U << 4;

struct PollEvent {
    int fd = -1;
    uint32_t events = 0;
};

class PollBackend {
public:
    virtual ~PollBackend() = default;
    static std::unique_ptr<PollBackend> create();

    virtual bool init(std::string &error) = 0;
    virtual int add(int fd, uint32_t events) = 0;
    virtual int mod(int fd, uint32_t events) = 0;
    virtual int del(int fd) = 0;
    virtual int wait(PollEvent *events, int max_events, int timeout_ms) = 0;
    virtual void wake() = 0;
    virtual void close_backend() = 0;
};

} /* namespace rl6 */

#endif /* STPD_RL6_NATIVE_POLL_BACKEND_HPP */
