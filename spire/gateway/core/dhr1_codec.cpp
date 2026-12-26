#include "dhr1_codec.hpp"

#include <cmath>
#include <cstring>

namespace rl6 {

namespace {

uint16_t read_u16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) |
           (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64(const uint8_t *p) {
    uint64_t value = 0;
    for (int i = 7; i >= 0; --i) {
        value = (value << 8) | static_cast<uint64_t>(p[i]);
    }
    return value;
}

float read_f32(const uint8_t *p) {
    const uint32_t bits = read_u32(p);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void write_u16(uint8_t *p, uint16_t value) {
    p[0] = static_cast<uint8_t>(value & 0xFFU);
    p[1] = static_cast<uint8_t>((value >> 8) & 0xFFU);
}

void write_u32(uint8_t *p, uint32_t value) {
    p[0] = static_cast<uint8_t>(value & 0xFFU);
    p[1] = static_cast<uint8_t>((value >> 8) & 0xFFU);
    p[2] = static_cast<uint8_t>((value >> 16) & 0xFFU);
    p[3] = static_cast<uint8_t>((value >> 24) & 0xFFU);
}

void write_u64(uint8_t *p, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((value >> (8 * i)) & 0xFFU);
    }
}

bool is_dhr1_magic(const uint8_t *p) {
    return p[0] == 'D' && p[1] == 'H' && p[2] == 'R' && p[3] == '1';
}

} /* namespace */

bool dhr1_decode_request_header(const uint8_t *bytes,
                                Dhr1RequestHeader &out,
                                std::string &error) {
    if (bytes == nullptr) {
        error = "dhr1_header_null";
        return false;
    }
    if (!is_dhr1_magic(bytes)) {
        error = "dhr1_magic: not a DHR1 request";
        return false;
    }
    const uint16_t version = read_u16(bytes + 4);
    if (version != kDhr1Version) {
        error = "dhr1_version: unsupported DHR1 version";
        return false;
    }
    const uint16_t flags = read_u16(bytes + 6);
    const uint32_t frame_len = read_u32(bytes + 8);
    const uint64_t snapshot_id = read_u64(bytes + 12);
    const uint64_t control_token = read_u64(bytes + 20);
    const uint32_t reserved = read_u32(bytes + 28);
    if (reserved != 0) {
        error = "dhr1_reserved: request reserved field must be zero";
        return false;
    }
    if (frame_len == 0) {
        error = "dhr1_empty_frame: frame length must be positive";
        return false;
    }
    if (frame_len > kDhr1MaxFrameBytes) {
        error = "dhr1_frame_oversized: frame exceeds limit";
        return false;
    }
    const uint16_t message = static_cast<uint16_t>(flags & kDhr1MsgFlagsMask);
    if (message != kDhr1MsgDecide && message != kDhr1MsgCommitAck) {
        error = "dhr1_flags: unsupported DHR1 message flags";
        return false;
    }
    const uint16_t arm_flags = static_cast<uint16_t>(
        flags & (kDhr1FlagGreedyArm | kDhr1FlagControlArm));
    if (arm_flags == (kDhr1FlagGreedyArm | kDhr1FlagControlArm)) {
        error = "dhr1_flags: conflicting greedy and control arm flags";
        return false;
    }
    if (message == kDhr1MsgCommitAck &&
        frame_len != kDhr1CommitAckBytes) {
        error = "dhr1_commit_ack_length: CommitAck frame_len must be 48";
        return false;
    }
    out.flags = flags;
    out.frame_len = frame_len;
    out.snapshot_id = snapshot_id;
    out.control_token = control_token;
    out.message_type = message;
    return true;
}

bool dhr1_decode_commit_ack(const uint8_t *bytes,
                            Dhr1CommitAck &out,
                            std::string &error) {
    if (bytes == nullptr) {
        error = "dhr1_commit_ack_null";
        return false;
    }
    const uint64_t receipt_id = read_u64(bytes + 0);
    const uint8_t status = bytes[8];
    const uint8_t terminal = bytes[9];
    const uint16_t outcome_class = read_u16(bytes + 10);
    const uint8_t ascension = bytes[12];
    const uint8_t combat = bytes[13];
    const uint16_t reserved_u16 = read_u16(bytes + 14);
    const float reward = read_f32(bytes + 16);
    const float hp_target = read_f32(bytes + 20);
    const uint64_t episode_id = read_u64(bytes + 24);
    const uint64_t step_index = read_u64(bytes + 32);
    const uint32_t next_flags = read_u32(bytes + 40);
    const uint32_t reserved_u32 = read_u32(bytes + 44);
    if (reserved_u16 != 0 || reserved_u32 != 0) {
        error = "dhr1_commit_ack_reserved: reserved fields must be zero";
        return false;
    }
    if (status < kReceiptDelivered || status > kReceiptEnvCrash) {
        error = "dhr1_commit_ack_status: unknown commit status";
        return false;
    }
    if (terminal > 1 || combat > 1) {
        error = "dhr1_commit_ack_flag: terminal/combat must be 0 or 1";
        return false;
    }
    if (outcome_class >= RL6_OUTCOME_CLASSES) {
        error = "dhr1_commit_ack_outcome_class: outcome class out of range";
        return false;
    }
    if (ascension > 10) {
        error = "dhr1_commit_ack_ascension: ascension out of range";
        return false;
    }
    if (!std::isfinite(reward) || !std::isfinite(hp_target)) {
        error = "dhr1_commit_ack_finite: reward/hp_target must be finite";
        return false;
    }
    if ((next_flags & ~kCommitAckNextFlagsMask) != 0) {
        error = "dhr1_commit_ack_next_flags: unsupported next_flags bits";
        return false;
    }
    if ((next_flags & RL6_NEXT_FLAG_BUDGET_LOSS) != 0 &&
        (status != kReceiptDelivered || !terminal || hp_target != 0.0f ||
         outcome_class == 49 ||
         (next_flags & (RL6_NEXT_FLAG_HAS_SUCCESSOR | RL6_NEXT_FLAG_TRUNCATED)) != 0)) {
        error = "dhr1_commit_ack_budget_loss: expected a delivered terminal loss";
        return false;
    }
    out.receipt_id = receipt_id;
    out.commit_status = status;
    out.terminal = terminal != 0;
    out.outcome_class = outcome_class;
    out.ascension = ascension;
    out.combat = combat != 0;
    out.reward = reward;
    out.hp_target = hp_target;
    out.episode_id = episode_id;
    out.step_index = step_index;
    out.next_flags = next_flags;
    return true;
}

void dhr1_encode_response(uint8_t out[kDhr1ResponseHeaderBytes],
                          uint8_t status,
                          uint16_t action_index,
                          uint64_t receipt_id,
                          uint32_t detail_length) {
    out[0] = 'D';
    out[1] = 'H';
    out[2] = 'R';
    out[3] = '1';
    write_u16(out + 4, kDhr1Version);
    out[6] = status;
    out[7] = 0;
    write_u16(out + 8, action_index);
    write_u16(out + 10, 0);
    write_u64(out + 12, receipt_id);
    write_u32(out + 20, detail_length);
}

void Dhr1StreamParser::append(const uint8_t *data, size_t length) {
    if (data == nullptr || length == 0) {
        return;
    }
    if (offset_ > 0) {
        buffer_.erase(buffer_.begin(),
                      buffer_.begin() + static_cast<std::ptrdiff_t>(offset_));
        offset_ = 0;
    }
    buffer_.insert(buffer_.end(), data, data + length);
}

int Dhr1StreamParser::next(Dhr1Frame &out,
                           std::string &error,
                           bool &close_connection) {
    error.clear();
    close_connection = false;
    if (buffer_.size() - offset_ < kDhr1RequestHeaderBytes) {
        return 0;
    }
    const uint8_t *header_bytes = buffer_.data() + offset_;
    Dhr1RequestHeader header;
    if (!dhr1_decode_request_header(header_bytes, header, error)) {
        close_connection = true;
        buffer_.clear();
        offset_ = 0;
        return -1;
    }
    const size_t total = kDhr1RequestHeaderBytes + header.frame_len;
    if (buffer_.size() - offset_ < total) {
        return 0;
    }
    if (header.message_type == kDhr1MsgCommitAck) {
        Dhr1CommitAck ack;
        if (!dhr1_decode_commit_ack(
                header_bytes + kDhr1RequestHeaderBytes, ack, error)) {
            /* The payload body is consumed and the stream stays framed. */
            offset_ += total;
            if (offset_ == buffer_.size()) {
                buffer_.clear();
                offset_ = 0;
            }
            return -1;
        }
        out.is_commit_ack = true;
        out.header = header;
        out.ack = ack;
        out.frame.clear();
        offset_ += total;
        if (offset_ == buffer_.size()) {
            buffer_.clear();
            offset_ = 0;
        }
        return 1;
    }
    out.is_commit_ack = false;
    out.header = header;
    out.ack = Dhr1CommitAck{};
    out.frame.assign(header_bytes + kDhr1RequestHeaderBytes,
                     header_bytes + total);
    offset_ += total;
    if (offset_ == buffer_.size()) {
        buffer_.clear();
        offset_ = 0;
    }
    return 1;
}

} /* namespace rl6 */
