#ifndef STPD_RL6_NATIVE_SHM_ARENA_HPP
#define STPD_RL6_NATIVE_SHM_ARENA_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "abi.h"

namespace rl6 {

uint32_t crc32_ieee_update(uint32_t crc, const void *data, size_t length);
uint32_t crc32_ieee(const void *data, size_t length);
uint32_t chunk_descriptor_crc(const Rl6ChunkDescriptor &descriptor);
uint64_t fnv1a64(const char *data, size_t length);
uint64_t monotonic_ns();
uint64_t wall_ns();

/* In-flight row payload owned by gateway heap until a chunk is finalized
 * and written sequentially to SHM. Decouples slow/abandoned connections
 * from the circular SHM arena (eliminates producer head-of-line blocking). */
using RowBufferPtr = std::shared_ptr<std::vector<uint8_t>>;

struct RowAllocation {
    uint64_t offset = 0;          /* monotonic arena byte offset */
    uint32_t generation = 0;      /* monotonic, >= 1 */
    uint32_t total_row_bytes = 0; /* 64-byte aligned */
    uint8_t *data = nullptr;      /* mapped memory at base + arena_offset + off % arena_bytes */
};

class ShmArena {
public:
    static bool create(const std::string &name,
                       uint64_t arena_bytes,
                       uint64_t chunk_ring_capacity,
                       uint64_t schema_hash_u64,
                       uint64_t encoder_sha_u64,
                       uint64_t vocab_version_token,
                       uint32_t max_policy_lag,
                       std::unique_ptr<ShmArena> &out,
                       std::string &error);
    ~ShmArena();

    ShmArena(const ShmArena &) = delete;
    ShmArena &operator=(const ShmArena &) = delete;

    bool allocate_row(size_t total_row_bytes, RowAllocation &out);
    bool publish_chunk(Rl6ChunkDescriptor descriptor, uint64_t *out_seq);
    /*
     * Atomically reserves space for all finalized chunk rows against consumer
     * arena_safe_tail & chunk ring capacity, copies rows sequentially into SHM
     * stamping generation and optional HAS_BOOTSTRAP on the final row, and
     * publishes the Rl6ChunkDescriptor. All-or-nothing: on consumer backpressure
     * writes zero bytes and returns false.
     */
    bool publish_rows_as_chunk(const std::vector<RowBufferPtr> &rows,
                               Rl6ChunkDescriptor descriptor,
                               bool mark_last_row_bootstrap,
                               int32_t audit_sample_modulus,
                               uint64_t *out_seq,
                               bool *out_audit);

    Rl6RegionHeader *header() const { return header_; }
    uint8_t *base() const { return base_; }
    uint8_t *arena_base() const { return base_ ? base_ + arena_offset_ : nullptr; }
    uint8_t *row_data(uint64_t monotonic_offset) const;
    uint64_t arena_bytes() const { return arena_bytes_; }
    uint64_t arena_offset() const { return arena_offset_; }
    uint64_t chunk_ring_capacity() const { return chunk_ring_capacity_; }
    uint64_t write_chunk_seq() const;
    uint64_t policy_version() const;
    void set_policy_version(uint64_t version);
    uint64_t arena_bytes_used() const;
    bool consumer_backpressured() const;
    uint64_t backpressure_events() const { return backpressure_events_.load(); }
    double utilization_ratio() const;
    void set_state(uint32_t state);
    void begin_drain();
    void close_region();
    bool closed() const { return base_ == nullptr; }
    const std::string &name() const { return name_; }
    bool is_owner() const { return owner_; }

private:
    ShmArena() = default;
    void unlink_name();

    std::string name_;
    bool posix_shm_ = false;
    bool owner_ = false;
    int fd_ = -1;
    uint8_t *base_ = nullptr;
    size_t mapping_bytes_ = 0;
    Rl6RegionHeader *header_ = nullptr;
    uint64_t arena_offset_ = 0;
    uint64_t arena_bytes_ = 0;
    uint64_t chunk_ring_offset_ = 0;
    uint64_t chunk_ring_capacity_ = 0;

    std::mutex alloc_mu_;
    uint64_t cursor_ = 0;
    uint64_t generation_ = 0;
    std::atomic<uint64_t> backpressure_events_{0};
    std::mutex publish_mu_;
};

} /* namespace rl6 */

#endif /* STPD_RL6_NATIVE_SHM_ARENA_HPP */
