#ifndef STPD_RL6_NATIVE_DHR1_CODEC_HPP
#define STPD_RL6_NATIVE_DHR1_CODEC_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "abi.h"

namespace rl6 {

constexpr uint16_t kDhr1Version = 1;
constexpr size_t kDhr1RequestHeaderBytes = 32;
constexpr size_t kDhr1ResponseHeaderBytes = 24;
constexpr size_t kDhr1CommitAckBytes = 48;
constexpr uint32_t kDhr1MaxFrameBytes = 1U << 20;
constexpr uint16_t kDhr1MsgFlagsMask = 0x0003U;
constexpr uint16_t kDhr1MsgDecide = 0;
constexpr uint16_t kDhr1MsgCommitAck = 1;
/* Optional client-declared arm bits in DHR1 request header flags (upper bits).
 * When neither bit is set (legacy clients), the gateway keeps its connection-id
 * greedy_worker_fraction assignment. */
constexpr uint16_t kDhr1FlagGreedyArm = 0x0004U;
constexpr uint16_t kDhr1FlagControlArm = 0x0008U;
constexpr uint32_t kCommitAckNextFlagsMask =
    RL6_NEXT_FLAG_HAS_SUCCESSOR | RL6_NEXT_FLAG_PROBLEM_SAVE |
    RL6_NEXT_FLAG_SAVE_START | RL6_NEXT_FLAG_TRUNCATED;

enum DirectReceiptStatus : uint8_t {
    kReceiptDelivered = 1,
    kReceiptNotStarted = 2,
    kReceiptUnknown = 3,
    kReceiptEnvCrash = 4
};

struct Dhr1RequestHeader {
    uint16_t flags = 0;
    uint32_t frame_len = 0;
    uint64_t snapshot_id = 0;
    uint64_t control_token = 0;
    uint16_t message_type = 0;
};

struct Dhr1CommitAck {
    uint64_t receipt_id = 0;
    uint8_t commit_status = 0;
    bool terminal = false;
    uint16_t outcome_class = 0;
    uint8_t ascension = 0;
    bool combat = false;
    float reward = 0.0f;
    float hp_target = 0.0f;
    uint64_t episode_id = 0;
    uint64_t step_index = 0;
    uint32_t next_flags = 0;
};

struct Dhr1Frame {
    bool is_commit_ack = false;
    Dhr1RequestHeader header;
    Dhr1CommitAck ack;
    std::vector<uint8_t> frame;
};

bool dhr1_decode_request_header(const uint8_t *bytes,
                                Dhr1RequestHeader &out,
                                std::string &error);
bool dhr1_decode_commit_ack(const uint8_t *bytes,
                            Dhr1CommitAck &out,
                            std::string &error);
void dhr1_encode_response(uint8_t out[kDhr1ResponseHeaderBytes],
                          uint8_t status,
                          uint16_t action_index,
                          uint64_t receipt_id,
                          uint32_t detail_length = 0);

/*
 * Incremental DHR1 stream parser.  Safely handles byte-by-byte fragmented
 * reads and multiple frames coalesced in one recv().
 */
class Dhr1StreamParser {
public:
    /*
     * Returns:
     *   1  -> `out` holds one fully validated frame
     *   0  -> need more bytes
     *  -1  -> protocol error (`error` set).  `close_connection` is true for a
     *         framing violation that invalidates the stream boundary, false for
     *         a malformed CommitAck payload whose 48-byte body was consumed.
     */
    int next(Dhr1Frame &out,
             std::string &error,
             bool &close_connection);

    void append(const uint8_t *data, size_t length);
    size_t buffered() const { return buffer_.size(); }
    void reset() { buffer_.clear(); }

private:
    std::vector<uint8_t> buffer_;
    size_t offset_ = 0;
};

} /* namespace rl6 */

#endif /* STPD_RL6_NATIVE_DHR1_CODEC_HPP */
