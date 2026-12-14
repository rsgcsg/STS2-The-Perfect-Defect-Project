#include "shm_arena.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace rl6 {

namespace {

constexpr uint64_t kDefaultArenaBytes = 64ULL << 20;
constexpr uint64_t kDefaultChunkRing = 1024ULL;

uint64_t align64(uint64_t value) {
    return (value + 63ULL) & ~63ULL;
}

} /* namespace */

uint32_t crc32_ieee_update(uint32_t crc, const void *data, size_t length) {
    struct CrcTables {
        uint32_t t[8][256];
        CrcTables() {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
                }
                t[0][i] = c;
            }
            for (int s = 1; s < 8; ++s) {
                for (uint32_t i = 0; i < 256; ++i) {
                    const uint32_t prev = t[s - 1][i];
                    t[s][i] = (prev >> 8) ^ t[0][prev & 0xFFU];
                }
            }
        }
    };
    static const CrcTables tables;
    const uint8_t *p = static_cast<const uint8_t *>(data);
    while (length >= 8) {
        uint32_t lo = 0;
        uint32_t hi = 0;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + 4, 4);
        crc ^= lo;
        crc = tables.t[7][crc & 0xFFU] ^
              tables.t[6][(crc >> 8) & 0xFFU] ^
              tables.t[5][(crc >> 16) & 0xFFU] ^
              tables.t[4][(crc >> 24) & 0xFFU] ^
              tables.t[3][hi & 0xFFU] ^
              tables.t[2][(hi >> 8) & 0xFFU] ^
              tables.t[1][(hi >> 16) & 0xFFU] ^
              tables.t[0][(hi >> 24) & 0xFFU];
        p += 8;
        length -= 8;
    }
    while (length > 0) {
        crc = tables.t[0][(crc ^ *p++) & 0xFFU] ^ (crc >> 8);
        --length;
    }
    return crc;
}

uint32_t crc32_ieee(const void *data, size_t length) {
    return crc32_ieee_update(0xFFFFFFFFU, data, length) ^ 0xFFFFFFFFU;
}

uint32_t chunk_descriptor_crc(const Rl6ChunkDescriptor &descriptor) {
    Rl6ChunkDescriptor copy = descriptor;
    copy.descriptor_crc32 = 0;
    /* CRC over header fields + row tables + boundary/bootstrap.
     * The trailing episode_id string is not part of this CRC. */
    return crc32_ieee(&copy, offsetof(Rl6ChunkDescriptor, episode_id));
}

uint64_t fnv1a64(const char *data, size_t length) {
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < length; ++i) {
        hash ^= static_cast<uint8_t>(data[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint64_t monotonic_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint64_t wall_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

ShmArena::~ShmArena() {
    close_region();
}

void ShmArena::unlink_name() {
    if (name_.empty() || !owner_) {
        return;
    }
    if (posix_shm_) {
        shm_unlink(name_.c_str());
    } else {
        unlink(name_.c_str());
    }
    owner_ = false;
}

bool ShmArena::create(const std::string &name,
                      uint64_t arena_bytes,
                      uint64_t chunk_ring_capacity,
                      uint64_t schema_hash_u64,
                      uint64_t encoder_sha_u64,
                      uint64_t vocab_version_token,
                      uint32_t max_policy_lag,
                      std::unique_ptr<ShmArena> &out,
                      std::string &error) {
    error.clear();
    out.reset();
    if (name.empty()) {
        error = "rl6_shm_name_required";
        return false;
    }
    if (arena_bytes == 0) {
        arena_bytes = kDefaultArenaBytes;
    }
    arena_bytes = align64(arena_bytes);
    if (arena_bytes < 64) {
        error = "rl6_shm_arena_too_small";
        return false;
    }
    if (chunk_ring_capacity == 0) {
        chunk_ring_capacity = kDefaultChunkRing;
    }
    if (chunk_ring_capacity < 1 ||
        (chunk_ring_capacity & (chunk_ring_capacity - 1)) != 0) {
        error = "rl6_shm_chunk_ring_capacity_must_be_power_of_two";
        return false;
    }
    if (chunk_ring_capacity > (1ULL << 24)) {
        error = "rl6_shm_chunk_ring_capacity_too_large";
        return false;
    }
    const uint64_t chunk_ring_offset = align64(sizeof(Rl6RegionHeader));
    const uint64_t ring_bytes = chunk_ring_capacity * sizeof(Rl6ChunkDescriptor);
    if (ring_bytes / sizeof(Rl6ChunkDescriptor) != chunk_ring_capacity ||
        chunk_ring_offset > std::numeric_limits<uint64_t>::max() - ring_bytes) {
        error = "rl6_shm_size_overflow";
        return false;
    }
    const uint64_t arena_offset = align64(chunk_ring_offset + ring_bytes);
    if (arena_offset > std::numeric_limits<uint64_t>::max() - arena_bytes) {
        error = "rl6_shm_size_overflow";
        return false;
    }
    const uint64_t region_bytes = arena_offset + arena_bytes;
    if (region_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        error = "rl6_shm_size_overflow";
        return false;
    }

    std::unique_ptr<ShmArena> arena(new ShmArena());
    arena->name_ = name;
    arena->posix_shm_ = name.size() > 1 && name[0] == '/' &&
                        name.find('/', 1) == std::string::npos;
    arena->owner_ = true;
    arena->arena_bytes_ = arena_bytes;
    arena->arena_offset_ = arena_offset;
    arena->chunk_ring_offset_ = chunk_ring_offset;
    arena->chunk_ring_capacity_ = chunk_ring_capacity;

    if (arena->posix_shm_) {
        arena->fd_ = shm_open(name.c_str(), O_CREAT | O_RDWR, 0666);
    } else {
        try {
            const std::filesystem::path path(name);
            if (path.has_parent_path()) {
                std::filesystem::create_directories(path.parent_path());
            }
        } catch (...) {
            /* open() reports the exact filesystem failure below. */
        }
        arena->fd_ = open(name.c_str(), O_CREAT | O_RDWR, 0666);
    }
    if (arena->fd_ < 0) {
        error = std::string("rl6_shm_open_failed:") + std::strerror(errno);
        return false;
    }
    if (ftruncate(arena->fd_, static_cast<off_t>(region_bytes)) != 0) {
        error = std::string("rl6_shm_ftruncate_failed:") + std::strerror(errno);
        arena->unlink_name();
        close(arena->fd_);
        arena->fd_ = -1;
        return false;
    }
    void *mapped = mmap(nullptr, static_cast<size_t>(region_bytes),
                        PROT_READ | PROT_WRITE, MAP_SHARED, arena->fd_, 0);
    if (mapped == MAP_FAILED) {
        error = std::string("rl6_shm_mmap_failed:") + std::strerror(errno);
        arena->unlink_name();
        close(arena->fd_);
        arena->fd_ = -1;
        return false;
    }
    arena->base_ = static_cast<uint8_t *>(mapped);
    arena->mapping_bytes_ = static_cast<size_t>(region_bytes);
    std::memset(arena->base_, 0, arena->mapping_bytes_);
    Rl6RegionHeader *header =
        reinterpret_cast<Rl6RegionHeader *>(arena->base_);
    arena->header_ = header;

    header->magic = RL6_NATIVE_MAGIC;
    header->abi_version = RL6_NATIVE_ABI_VERSION;
    header->header_bytes = static_cast<uint32_t>(sizeof(Rl6RegionHeader));
    header->schema_hash_u64 = schema_hash_u64;
    header->encoder_sha_u64 = encoder_sha_u64;
    header->vocab_version_token = vocab_version_token;
    const uint64_t wall = wall_ns();
    header->run_id_hi = wall;
    header->run_id_lo = static_cast<uint64_t>(getpid());
    header->region_bytes = region_bytes;
    header->chunk_ring_offset = chunk_ring_offset;
    header->chunk_ring_capacity = chunk_ring_capacity;
    header->arena_offset = arena_offset;
    header->arena_bytes = arena_bytes;
    header->created_monotonic_ns = monotonic_ns();
    header->max_policy_lag = max_policy_lag;
    header->outcome_classes = RL6_OUTCOME_CLASSES;
    header->producer_pid = static_cast<uint32_t>(getpid());
    __atomic_store_n(&header->write_chunk_seq, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&header->arena_write_cursor, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&header->published_policy_version, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&header->consumed_chunk_seq, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&header->arena_safe_tail, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&header->state,
                     static_cast<uint32_t>(RL6_REGION_RUNNING),
                     __ATOMIC_RELEASE);
    out = std::move(arena);
    return true;
}

uint8_t *ShmArena::row_data(uint64_t monotonic_offset) const {
    if (base_ == nullptr || arena_bytes_ == 0) {
        return nullptr;
    }
    const uint64_t position = monotonic_offset % arena_bytes_;
    if (position >= arena_bytes_) {
        return nullptr;
    }
    return base_ + arena_offset_ + position;
}

void ShmArena::set_live_offset_provider(std::function<uint64_t()> provider) {
    std::lock_guard<std::mutex> lock(alloc_mu_);
    live_offset_provider_ = std::move(provider);
}

bool ShmArena::allocate_row(size_t total_row_bytes, RowAllocation &out) {
    const uint64_t length = align64(static_cast<uint64_t>(total_row_bytes));
    if (header_ == nullptr || length == 0 || length > arena_bytes_) {
        backpressure_events_.fetch_add(1);
        return false;
    }
    std::lock_guard<std::mutex> lock(alloc_mu_);
    if (header_ == nullptr) {
        return false;
    }
    uint64_t safe_tail =
        __atomic_load_n(&header_->arena_safe_tail, __ATOMIC_ACQUIRE);
    const uint64_t cursor = cursor_;
    uint64_t offset = cursor;
    const uint64_t position = cursor % arena_bytes_;
    /*
     * Before allowing any byte to be overwritten across a lap wrap (or when
     * consumer_safe_tail has advanced past rows still pinned in scheduler /
     * pending receipts / open episode buffers), clamp safe_tail to the
     * minimum live producer offset. Fast path: only scan when arena usage or
     * lap-wrap approaches capacity (cursor >= arena_bytes_).
     */
    if (live_offset_provider_ &&
        (cursor + length > arena_bytes_ ||
         (cursor >= safe_tail &&
          (cursor - safe_tail) + length > (arena_bytes_ * 3ULL) / 4ULL))) {
        const uint64_t producer_min = live_offset_provider_();
        if (producer_min < safe_tail) {
            safe_tail = producer_min;
        }
    }
    const uint64_t live_bytes =
        (cursor >= safe_tail && cursor - safe_tail < arena_bytes_)
            ? cursor - safe_tail
            : (cursor >= safe_tail ? arena_bytes_ + 1 : 0);
    bool fits = false;
    if (live_bytes > arena_bytes_) {
        fits = false; /* more than a full lap is still live */
    } else if (position + length <= arena_bytes_) {
        /* Contiguous append in the current lap. */
        fits = live_bytes + length <= arena_bytes_;
    } else {
        /* Pad the remaining bytes of this lap and start at offset 0 of the
         * next lap; a row is never split across the end of the arena. */
        offset = cursor + (arena_bytes_ - position);
        if (live_bytes == 0) {
            fits = length <= arena_bytes_;
        } else {
            const uint64_t safe_pos = safe_tail % arena_bytes_;
            const bool live_wraps =
                safe_tail / arena_bytes_ != cursor / arena_bytes_;
            /* Free prefix at the start of the new lap is [0, safe_pos). */
            fits = !live_wraps && length <= safe_pos;
        }
    }
    if (!fits) {
        backpressure_events_.fetch_add(1);
        return false;
    }
    const uint32_t generation = ++generation_;
    cursor_ = offset + length;
    __atomic_store_n(&header_->arena_write_cursor, cursor_, __ATOMIC_RELEASE);
    out.offset = offset;
    out.generation = generation;
    out.total_row_bytes = static_cast<uint32_t>(length);
    out.data = base_ + arena_offset_ + (offset % arena_bytes_);
    return true;
}

bool ShmArena::publish_chunk(Rl6ChunkDescriptor descriptor, uint64_t *out_seq) {
    if (header_ == nullptr || base_ == nullptr) {
        return false;
    }
    if (descriptor.row_count < 1 || descriptor.row_count > RL6_MAX_CHUNK_ROWS) {
        return false;
    }
    std::lock_guard<std::mutex> lock(publish_mu_);
    if (header_ == nullptr) {
        return false;
    }
    const uint64_t seq =
        __atomic_load_n(&header_->write_chunk_seq, __ATOMIC_RELAXED) + 1ULL;
    descriptor.chunk_id = seq;
    descriptor.descriptor_crc32 = chunk_descriptor_crc(descriptor);
    const uint64_t slot = seq & (chunk_ring_capacity_ - 1ULL);
    Rl6ChunkDescriptor *slots = reinterpret_cast<Rl6ChunkDescriptor *>(
        base_ + chunk_ring_offset_);
    std::memcpy(&slots[slot], &descriptor, sizeof(Rl6ChunkDescriptor));
    __atomic_store_n(&header_->write_chunk_seq, seq, __ATOMIC_RELEASE);
    if (out_seq != nullptr) {
        *out_seq = seq;
    }
    return true;
}

uint64_t ShmArena::write_chunk_seq() const {
    if (header_ == nullptr) {
        return 0;
    }
    return __atomic_load_n(&header_->write_chunk_seq, __ATOMIC_ACQUIRE);
}

uint64_t ShmArena::policy_version() const {
    if (header_ == nullptr) {
        return 0;
    }
    return __atomic_load_n(&header_->published_policy_version, __ATOMIC_ACQUIRE);
}

void ShmArena::set_policy_version(uint64_t version) {
    if (header_ != nullptr) {
        __atomic_store_n(&header_->published_policy_version, version,
                         __ATOMIC_RELEASE);
    }
}

uint64_t ShmArena::arena_bytes_used() const {
    if (header_ == nullptr || arena_bytes_ == 0) {
        return 0;
    }
    const uint64_t cursor =
        __atomic_load_n(&header_->arena_write_cursor, __ATOMIC_ACQUIRE);
    const uint64_t safe =
        __atomic_load_n(&header_->arena_safe_tail, __ATOMIC_ACQUIRE);
    const uint64_t used = cursor >= safe ? cursor - safe : 0;
    return used > arena_bytes_ ? arena_bytes_ : used;
}

double ShmArena::utilization_ratio() const {
    if (arena_bytes_ == 0) {
        return 0.0;
    }
    return static_cast<double>(arena_bytes_used()) /
           static_cast<double>(arena_bytes_);
}

void ShmArena::set_state(uint32_t state) {
    if (header_ != nullptr) {
        __atomic_store_n(&header_->state, state, __ATOMIC_RELEASE);
    }
}

void ShmArena::begin_drain() {
    set_state(RL6_REGION_DRAINING);
}

void ShmArena::close_region() {
    if (header_ != nullptr) {
        set_state(RL6_REGION_DRAINING);
        set_state(RL6_REGION_CLOSED);
    }
    if (base_ != nullptr) {
        munmap(base_, mapping_bytes_);
        base_ = nullptr;
        header_ = nullptr;
        mapping_bytes_ = 0;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
    unlink_name();
}

} /* namespace rl6 */
