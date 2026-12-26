#include "shm_reader.hpp"
#include "shm_arena.hpp"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

constexpr int32_t kDefaultGatherThreads = 4;

uint32_t shm_crc32_ieee(const void *data, size_t length) {
    return rl6::crc32_ieee(data, length);
}

/* Byte-identical to Track A's rl6::chunk_descriptor_crc(). */
uint32_t descriptor_crc(const Rl6ChunkDescriptor &descriptor) {
    Rl6ChunkDescriptor copy = descriptor;
    copy.descriptor_crc32 = 0;
    return shm_crc32_ieee(&copy,
                          offsetof(Rl6ChunkDescriptor, episode_id));
}

struct ShmReaderHandle {
    int fd = -1;
    uint8_t *base = nullptr;
    size_t map_bytes = 0;
    Rl6RegionHeader *header = nullptr;
    Rl6ChunkDescriptor *ring = nullptr;
    uint8_t *arena = nullptr;
    uint64_t chunk_ring_capacity = 0;
    uint64_t arena_bytes = 0;
    bool allow_consume_ack = false;
    bool posix_shm = false;
    std::mutex error_mu;
    std::string last_error;
};

void write_err(char *buf, size_t cap, const std::string &message) {
    if (buf == nullptr || cap == 0) {
        return;
    }
    const size_t copy = message.size() < cap - 1 ? message.size() : cap - 1;
    if (copy > 0) {
        std::memcpy(buf, message.data(), copy);
    }
    buf[copy] = '\0';
}

void set_handle_error(ShmReaderHandle *handle, const std::string &message) {
    if (handle == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(handle->error_mu);
    handle->last_error = message;
}

int32_t fail(ShmReaderHandle *handle, int32_t code,
             const std::string &message) {
    set_handle_error(handle, message);
    return code;
}

void destroy_handle(ShmReaderHandle *handle) {
    if (handle == nullptr) {
        return;
    }
    if (handle->base != nullptr && handle->map_bytes > 0) {
        munmap(handle->base, handle->map_bytes);
        handle->base = nullptr;
    }
    if (handle->fd >= 0) {
        close(handle->fd);
        handle->fd = -1;
    }
    delete handle;
}

uint16_t rd_u16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd_u32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int32_t rd_i32(const uint8_t *p) {
    const uint32_t raw = rd_u32(p);
    int32_t value = 0;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
}

bool dense_ptrs_complete(const Rl6DenseBatchPtrs *ptrs) {
    if (ptrs == nullptr) {
        return false;
    }
    return ptrs->entity_kind != nullptr && ptrs->entity_def != nullptr &&
           ptrs->entity_aux_def != nullptr &&
           ptrs->entity_zone != nullptr && ptrs->entity_flags != nullptr &&
           ptrs->entity_nums != nullptr && ptrs->entity_num_mask != nullptr &&
           ptrs->scene_valid != nullptr && ptrs->entity_pos != nullptr &&
           ptrs->pos_mask != nullptr && ptrs->global_nums != nullptr &&
           ptrs->global_mask != nullptr && ptrs->action_kind != nullptr &&
           ptrs->action_src_idx != nullptr && ptrs->action_dst_idx != nullptr &&
           ptrs->action_nums != nullptr && ptrs->action_num_mask != nullptr &&
           ptrs->action_valid != nullptr && ptrs->floor != nullptr &&
           ptrs->bosses_cleared != nullptr && ptrs->ascension != nullptr &&
           ptrs->step_fraction != nullptr;
}

void *open_reader(const char *shm_name,
                  uint64_t expected_schema_hash,
                  uint64_t expected_encoder_sha,
                  int32_t allow_consume_ack,
                  char *err_buf,
                  size_t err_cap) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    if (shm_name == nullptr || shm_name[0] == '\0') {
        write_err(err_buf, err_cap, "rl6_shm_reader_name_required");
        return nullptr;
    }
    const std::string name(shm_name);
    /* Same classification as Track A ShmArena::create(). */
    const bool posix_shm = name.size() > 1 && name[0] == '/' &&
                           name.find('/', 1) == std::string::npos;
    const bool allow_ack = allow_consume_ack != 0;
    int fd = -1;
    if (posix_shm) {
        fd = shm_open(name.c_str(), allow_ack ? O_RDWR : O_RDONLY, 0);
    } else {
        fd = open(name.c_str(), allow_ack ? O_RDWR : O_RDONLY, 0);
    }
    if (fd < 0) {
        write_err(err_buf, err_cap,
                  std::string("rl6_shm_reader_open_failed:") +
                      std::strerror(errno));
        return nullptr;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0) {
        write_err(err_buf, err_cap,
                  std::string("rl6_shm_reader_fstat_failed:") +
                      std::strerror(errno));
        close(fd);
        return nullptr;
    }
    if (st.st_size <= 0 ||
        static_cast<uint64_t>(st.st_size) < sizeof(Rl6RegionHeader)) {
        write_err(err_buf, err_cap, "rl6_shm_reader_region_too_small");
        close(fd);
        return nullptr;
    }
    const size_t map_bytes = static_cast<size_t>(st.st_size);
    const int prot = PROT_READ | (allow_ack ? PROT_WRITE : 0);
    void *mapped = mmap(nullptr, map_bytes, prot, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        write_err(err_buf, err_cap,
                  std::string("rl6_shm_reader_mmap_failed:") +
                      std::strerror(errno));
        close(fd);
        return nullptr;
    }
    uint8_t *base = static_cast<uint8_t *>(mapped);
    Rl6RegionHeader *header = reinterpret_cast<Rl6RegionHeader *>(base);
    auto fail_open = [&](const std::string &message) -> void * {
        write_err(err_buf, err_cap, message);
        munmap(base, map_bytes);
        close(fd);
        return nullptr;
    };
    if (header->magic != RL6_NATIVE_MAGIC) {
        return fail_open("rl6_shm_reader_bad_magic");
    }
    if (header->abi_version != RL6_NATIVE_ABI_VERSION) {
        return fail_open("rl6_shm_reader_abi_version_mismatch");
    }
    if (header->outcome_classes != RL6_OUTCOME_CLASSES) {
        return fail_open("rl6_shm_reader_outcome_classes_mismatch");
    }
    if (header->schema_hash_u64 != expected_schema_hash) {
        return fail_open("rl6_shm_reader_schema_hash_mismatch");
    }
    if (header->encoder_sha_u64 != expected_encoder_sha) {
        return fail_open("rl6_shm_reader_encoder_sha_mismatch");
    }
    if (header->region_bytes < sizeof(Rl6RegionHeader) ||
        header->region_bytes > static_cast<uint64_t>(map_bytes)) {
        return fail_open("rl6_shm_reader_region_bytes_invalid");
    }
    const uint64_t region = header->region_bytes;
    if (header->header_bytes < sizeof(Rl6RegionHeader) ||
        header->header_bytes > region) {
        return fail_open("rl6_shm_reader_header_bytes_invalid");
    }
    const uint64_t capacity = header->chunk_ring_capacity;
    if (capacity == 0 || (capacity & (capacity - 1)) != 0) {
        return fail_open("rl6_shm_reader_chunk_ring_capacity_invalid");
    }
    const uint64_t ring_offset = header->chunk_ring_offset;
    if (ring_offset < header->header_bytes || ring_offset > region) {
        return fail_open("rl6_shm_reader_chunk_ring_offset_invalid");
    }
    const uint64_t desc_size = static_cast<uint64_t>(sizeof(Rl6ChunkDescriptor));
    if (capacity > (region - ring_offset) / desc_size) {
        return fail_open("rl6_shm_reader_chunk_ring_out_of_bounds");
    }
    const uint64_t ring_end = ring_offset + capacity * desc_size;
    const uint64_t arena_offset = header->arena_offset;
    const uint64_t arena_bytes = header->arena_bytes;
    if (arena_offset < header->header_bytes ||
        arena_offset < ring_end ||
        arena_bytes == 0 ||
        arena_bytes > region - arena_offset) {
        return fail_open("rl6_shm_reader_arena_layout_invalid");
    }
    ShmReaderHandle *handle = new (std::nothrow) ShmReaderHandle();
    if (handle == nullptr) {
        return fail_open("rl6_shm_reader_out_of_memory");
    }
    handle->fd = fd;
    handle->base = base;
    handle->map_bytes = map_bytes;
    handle->header = header;
    handle->ring = reinterpret_cast<Rl6ChunkDescriptor *>(base + ring_offset);
    handle->arena = base + arena_offset;
    handle->chunk_ring_capacity = capacity;
    handle->arena_bytes = arena_bytes;
    handle->allow_consume_ack = allow_ack;
    handle->posix_shm = posix_shm;
    return handle;
}

int32_t gather_one_row(ShmReaderHandle *handle,
                       const Rl6DenseBatchPtrs &out,
                       uint64_t monotonic_offset,
                       uint32_t expected_generation,
                       int32_t row_index,
                       int32_t scene_len,
                       int32_t action_len,
                       int32_t *out_error,
                       std::string &out_error_message) {
    const uint64_t arena_bytes = handle->arena_bytes;
    const uint64_t byte_pos = monotonic_offset % arena_bytes;
    if (byte_pos > arena_bytes ||
        arena_bytes - byte_pos < sizeof(Rl6RowMeta)) {
        *out_error = RL6_SHM_ERR_BOUNDS;
        out_error_message =
            "rl6_shm_reader_gather_row_meta_out_of_bounds";
        return *out_error;
    }
    const uint8_t *row = handle->arena + byte_pos;
    Rl6RowMeta meta {};
    std::memcpy(&meta, row, sizeof(meta));
    if (meta.entity_count < 1 || meta.action_count < 1) {
        *out_error = RL6_SHM_ERR_CORRUPT_ROW;
        out_error_message = "rl6_shm_reader_gather_row_empty_shape";
        return *out_error;
    }
    const Rl6CompactLayout layout =
        rl6_compact_layout(meta.entity_count, meta.action_count);
    if (meta.payload_bytes != layout.payload_bytes ||
        layout.total_row_bytes < sizeof(Rl6RowMeta) ||
        layout.total_row_bytes > arena_bytes - byte_pos) {
        *out_error = RL6_SHM_ERR_CORRUPT_ROW;
        out_error_message = "rl6_shm_reader_gather_row_layout_invalid";
        return *out_error;
    }
    if (meta.generation != expected_generation) {
        *out_error = RL6_SHM_ERR_MISMATCH;
        out_error_message =
            "rl6_shm_reader_gather_generation_mismatch";
        return *out_error;
    }
    if ((meta.flags & RL6_ROW_FLAG_COMMITTED) == 0) {
        *out_error = RL6_SHM_ERR_CORRUPT_ROW;
        out_error_message = "rl6_shm_reader_gather_row_not_committed";
        return *out_error;
    }
    const int32_t entities = static_cast<int32_t>(meta.entity_count);
    const int32_t actions = static_cast<int32_t>(meta.action_count);
    if (entities > scene_len || actions > action_len) {
        *out_error = RL6_SHM_ERR_BOUNDS;
        out_error_message = "rl6_shm_reader_gather_row_exceeds_bucket";
        return *out_error;
    }
    const uint8_t *payload = row + sizeof(Rl6RowMeta);
    if (shm_crc32_ieee(payload, layout.payload_bytes) != meta.payload_crc32) {
        *out_error = RL6_SHM_ERR_CORRUPT_ROW;
        out_error_message = "rl6_shm_reader_gather_row_crc_mismatch";
        return *out_error;
    }
    const size_t S = static_cast<size_t>(scene_len);
    const size_t A = static_cast<size_t>(action_len);
    const size_t r = static_cast<size_t>(row_index);
    const size_t sb = r * S;
    const size_t ab = r * A;
    const size_t e = static_cast<size_t>(entities);
    const size_t a = static_cast<size_t>(actions);

    std::memset(out.entity_kind + sb, 0, S * sizeof(int64_t));
    std::memset(out.entity_def + sb, 0, S * sizeof(int64_t));
    std::memset(out.entity_aux_def + sb, 0, S * sizeof(int64_t));
    std::memset(out.entity_zone + sb, 0, S * sizeof(int64_t));
    std::memset(out.entity_flags + sb, 0, S * sizeof(int64_t));
    std::memset(out.entity_nums + sb * RL6_ENTITY_NUM_DIM, 0,
                S * RL6_ENTITY_NUM_DIM * sizeof(float));
    std::memset(out.entity_num_mask + sb * RL6_ENTITY_NUM_DIM, 0,
                S * RL6_ENTITY_NUM_DIM * sizeof(int8_t));
    std::memset(out.scene_valid + sb, 0, S * sizeof(uint8_t));
    std::memset(out.entity_pos + sb, 0, S * sizeof(int64_t));
    std::memset(out.pos_mask + sb, 0, S * sizeof(uint8_t));
    std::memset(out.global_nums + r * RL6_GLOBAL_NUM_DIM, 0,
                RL6_GLOBAL_NUM_DIM * sizeof(float));
    std::memset(out.global_mask + r * RL6_GLOBAL_NUM_DIM, 0,
                RL6_GLOBAL_NUM_DIM * sizeof(int8_t));
    std::memset(out.action_kind + ab, 0, A * sizeof(int64_t));
    for (size_t j = 0; j < A; ++j) {
        out.action_src_idx[ab + j] = -1;
        out.action_dst_idx[ab + j] = -1;
    }
    std::memset(out.action_nums + ab * RL6_ACTION_NUM_DIM, 0,
                A * RL6_ACTION_NUM_DIM * sizeof(float));
    std::memset(out.action_num_mask + ab * RL6_ACTION_NUM_DIM, 0,
                A * RL6_ACTION_NUM_DIM * sizeof(int8_t));
    std::memset(out.action_valid + ab, 0, A * sizeof(uint8_t));

    for (size_t i = 0; i < e; ++i) {
        out.entity_kind[sb + i] = static_cast<int64_t>(
            rd_u16(payload + layout.off_entity_kind + i * 2));
        out.entity_def[sb + i] = static_cast<int64_t>(
            rd_u32(payload + layout.off_entity_def + i * 4));
        out.entity_aux_def[sb + i] = static_cast<int64_t>(
            rd_u32(payload + layout.off_entity_aux_def + i * 4));
        out.entity_zone[sb + i] = static_cast<int64_t>(
            rd_u16(payload + layout.off_entity_zone + i * 2));
        out.entity_flags[sb + i] = static_cast<int64_t>(
            rd_u32(payload + layout.off_entity_flags + i * 4));
        out.entity_pos[sb + i] = static_cast<int64_t>(
            rd_i32(payload + layout.off_entity_pos + i * 4));
        out.pos_mask[sb + i] = payload[layout.off_pos_mask + i];
        out.scene_valid[sb + i] = payload[layout.off_scene_valid + i];
    }
    std::memcpy(out.entity_nums + sb * RL6_ENTITY_NUM_DIM,
                payload + layout.off_entity_nums,
                e * RL6_ENTITY_NUM_DIM * sizeof(float));
    std::memcpy(out.entity_num_mask + sb * RL6_ENTITY_NUM_DIM,
                payload + layout.off_entity_num_mask,
                e * RL6_ENTITY_NUM_DIM * sizeof(int8_t));
    std::memcpy(out.global_nums + r * RL6_GLOBAL_NUM_DIM,
                payload + layout.off_global_nums,
                RL6_GLOBAL_NUM_DIM * sizeof(float));
    std::memcpy(out.global_mask + r * RL6_GLOBAL_NUM_DIM,
                payload + layout.off_global_mask,
                RL6_GLOBAL_NUM_DIM * sizeof(int8_t));
    for (size_t i = 0; i < a; ++i) {
        out.action_kind[ab + i] = static_cast<int64_t>(
            rd_u16(payload + layout.off_action_kind + i * 2));
        out.action_src_idx[ab + i] = static_cast<int64_t>(
            rd_i32(payload + layout.off_action_src + i * 4));
        out.action_dst_idx[ab + i] = static_cast<int64_t>(
            rd_i32(payload + layout.off_action_dst + i * 4));
        out.action_valid[ab + i] = payload[layout.off_action_valid + i];
    }
    std::memcpy(out.action_nums + ab * RL6_ACTION_NUM_DIM,
                payload + layout.off_action_nums,
                a * RL6_ACTION_NUM_DIM * sizeof(float));
    std::memcpy(out.action_num_mask + ab * RL6_ACTION_NUM_DIM,
                payload + layout.off_action_num_mask,
                a * RL6_ACTION_NUM_DIM * sizeof(int8_t));
    out.floor[r] = static_cast<int64_t>(meta.floor);
    out.bosses_cleared[r] = static_cast<int64_t>(meta.bosses_cleared);
    out.ascension[r] = static_cast<int64_t>(meta.ascension);
    out.step_fraction[r] = meta.step_fraction;
    /* Fail-closed post-copy generation check against concurrent arena wrap. */
    std::atomic_thread_fence(std::memory_order_acquire);
    Rl6RowMeta post_meta {};
    std::memcpy(&post_meta, row, sizeof(post_meta));
    if (post_meta.generation != expected_generation ||
        post_meta.payload_crc32 != meta.payload_crc32) {
        *out_error = RL6_SHM_ERR_MISMATCH;
        out_error_message =
            "rl6_shm_reader_gather_post_copy_generation_mismatch";
        return *out_error;
    }
    *out_error = RL6_SHM_OK;
    return RL6_SHM_OK;
}

} /* namespace */

extern "C" uint32_t rl6_shm_reader_crc32(const void *data, size_t length) {
    if (data == nullptr && length > 0) {
        return 0;
    }
    return shm_crc32_ieee(data, length);
}

extern "C" uint32_t rl6_shm_reader_chunk_crc32(
    const Rl6ChunkDescriptor *descriptor) {
    if (descriptor == nullptr) {
        return 0;
    }
    return descriptor_crc(*descriptor);
}

extern "C" void *rl6_shm_reader_open(const char *shm_name,
                                     uint64_t expected_schema_hash,
                                     uint64_t expected_encoder_sha,
                                     char *err_buf,
                                     size_t err_cap) {
    return open_reader(shm_name, expected_schema_hash, expected_encoder_sha,
                       0, err_buf, err_cap);
}

extern "C" void *rl6_shm_reader_open_ex(const char *shm_name,
                                        uint64_t expected_schema_hash,
                                        uint64_t expected_encoder_sha,
                                        int32_t allow_consume_ack,
                                        char *err_buf,
                                        size_t err_cap) {
    return open_reader(shm_name, expected_schema_hash, expected_encoder_sha,
                       allow_consume_ack, err_buf, err_cap);
}

extern "C" int32_t rl6_shm_reader_poll_chunks(
    void *handle,
    uint64_t from_seq,
    int32_t max_chunks,
    Rl6ChunkDescriptor *out_chunks,
    uint64_t *out_write_seq,
    uint32_t *out_state) {
    ShmReaderHandle *reader = static_cast<ShmReaderHandle *>(handle);
    if (reader == nullptr || max_chunks < 0 ||
        (max_chunks > 0 && out_chunks == nullptr)) {
        return RL6_SHM_ERR_INVALID;
    }
    const uint64_t write_seq =
        __atomic_load_n(&reader->header->write_chunk_seq, __ATOMIC_ACQUIRE);
    const uint32_t state =
        __atomic_load_n(&reader->header->state, __ATOMIC_ACQUIRE);
    if (out_write_seq != nullptr) {
        *out_write_seq = write_seq;
    }
    if (out_state != nullptr) {
        *out_state = state;
    }
    const uint64_t start = from_seq == 0 ? 1ULL : from_seq;
    if (write_seq < start) {
        return 0;
    }
    const uint64_t available = write_seq - start + 1ULL;
    const uint64_t capacity = reader->chunk_ring_capacity;
    if (available > capacity) {
        return fail(reader, RL6_SHM_ERR_RING_OVERFLOW,
                    "rl6_shm_reader_ring_overrun");
    }
    const uint64_t want = static_cast<uint64_t>(max_chunks);
    const uint64_t count = available < want ? available : want;
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t seq = start + i;
        const uint64_t slot = seq & (capacity - 1ULL);
        Rl6ChunkDescriptor descriptor {};
        std::memcpy(&descriptor, &reader->ring[slot], sizeof(descriptor));
        if (descriptor.chunk_id != seq) {
            return fail(reader, RL6_SHM_ERR_CORRUPT_CHUNK,
                        "rl6_shm_reader_corrupt_descriptor_chunk_id:" +
                            std::to_string(seq));
        }
        if (descriptor.row_count < 1 ||
            descriptor.row_count > RL6_MAX_CHUNK_ROWS) {
            return fail(reader, RL6_SHM_ERR_CORRUPT_CHUNK,
                        "rl6_shm_reader_corrupt_descriptor_row_count:" +
                            std::to_string(seq));
        }
        if (descriptor.descriptor_crc32 != descriptor_crc(descriptor)) {
            return fail(reader, RL6_SHM_ERR_CORRUPT_CHUNK,
                        "rl6_shm_reader_corrupt_descriptor_crc:" +
                            std::to_string(seq));
        }
        std::memcpy(&out_chunks[i], &descriptor, sizeof(descriptor));
    }
    return static_cast<int32_t>(count);
}

extern "C" int32_t rl6_shm_reader_extract_chunk_rows(
    void *handle,
    const Rl6ChunkDescriptor *chunks,
    int32_t num_chunks,
    const Rl6ExtractedRowPtrs *out_ptrs) {
    ShmReaderHandle *reader = static_cast<ShmReaderHandle *>(handle);
    if (reader == nullptr || chunks == nullptr || out_ptrs == nullptr ||
        num_chunks <= 0) {
        return RL6_SHM_ERR_INVALID;
    }
    if (out_ptrs->step == nullptr || out_ptrs->action == nullptr ||
        out_ptrs->old_logp == nullptr || out_ptrs->reward == nullptr ||
        out_ptrs->value == nullptr || out_ptrs->hp_target == nullptr ||
        out_ptrs->weight == nullptr || out_ptrs->outcome_class == nullptr ||
        out_ptrs->ascension == nullptr ||
        out_ptrs->policy_version == nullptr || out_ptrs->flags == nullptr ||
        out_ptrs->entity_count == nullptr ||
        out_ptrs->action_count == nullptr ||
        out_ptrs->snapshot_id == nullptr ||
        out_ptrs->next_snapshot_id == nullptr ||
        out_ptrs->outcome_probs == nullptr ||
        out_ptrs->row_offsets == nullptr ||
        out_ptrs->row_generations == nullptr) {
        return fail(reader, RL6_SHM_ERR_INVALID,
                    "rl6_shm_reader_extract_output_pointer_missing");
    }
    std::vector<int64_t> chunk_base_out(static_cast<size_t>(num_chunks), 0);
    uint64_t total_rows = 0;
    for (int32_t c = 0; c < num_chunks; ++c) {
        if (chunks[c].row_count < 1 ||
            chunks[c].row_count > RL6_MAX_CHUNK_ROWS) {
            return fail(reader, RL6_SHM_ERR_CORRUPT_CHUNK,
                        "rl6_shm_reader_extract_bad_row_count:" +
                            std::to_string(c));
        }
        chunk_base_out[static_cast<size_t>(c)] = static_cast<int64_t>(total_rows);
        total_rows += chunks[c].row_count;
    }
    if (total_rows == 0 ||
        total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return fail(reader, RL6_SHM_ERR_BOUNDS,
                    "rl6_shm_reader_extract_row_total_invalid");
    }
    const uint64_t arena_bytes = reader->arena_bytes;
    int32_t threads = 1;
    if (total_rows >= 256 && num_chunks >= 4) {
        constexpr int32_t kExtractThreads = 8;
        threads = num_chunks < kExtractThreads ? num_chunks : kExtractThreads;
    }
    std::atomic<int32_t> first_error{RL6_SHM_OK};
    std::atomic<bool> stop{false};
    std::mutex error_mu;
    std::string error_message;
    auto record_error = [&](int32_t code, const std::string &msg) {
        bool expected = false;
        if (stop.compare_exchange_strong(expected, true,
                                         std::memory_order_acq_rel)) {
            first_error.store(code, std::memory_order_release);
            std::lock_guard<std::mutex> lock(error_mu);
            if (error_message.empty()) {
                error_message = msg;
            }
        }
    };
    auto worker = [&](int32_t c_begin, int32_t c_end) {
        for (int32_t c = c_begin; c < c_end; ++c) {
            if (stop.load(std::memory_order_relaxed)) {
                return;
            }
            const Rl6ChunkDescriptor &chunk = chunks[c];
            if (chunk.descriptor_crc32 != descriptor_crc(chunk)) {
                record_error(RL6_SHM_ERR_CORRUPT_CHUNK,
                             "rl6_shm_reader_extract_bad_descriptor_crc:" +
                                 std::to_string(c));
                return;
            }
            int64_t out_index = chunk_base_out[static_cast<size_t>(c)];
            for (uint32_t r = 0; r < chunk.row_count; ++r) {
                const uint64_t monotonic_offset = chunk.row_offsets[r];
                const uint64_t byte_pos = monotonic_offset % arena_bytes;
                const uint32_t row_total = chunk.row_total_bytes[r];
                if (byte_pos > arena_bytes ||
                    row_total < sizeof(Rl6RowMeta) ||
                    row_total > arena_bytes - byte_pos) {
                    record_error(RL6_SHM_ERR_CORRUPT_ROW,
                                 "rl6_shm_reader_extract_row_out_of_bounds:" +
                                     std::to_string(c) + ":" +
                                     std::to_string(r));
                    return;
                }
                const uint8_t *row = reader->arena + byte_pos;
                Rl6RowMeta meta {};
                std::memcpy(&meta, row, sizeof(meta));
                if (meta.entity_count < 1 || meta.action_count < 1) {
                    record_error(RL6_SHM_ERR_CORRUPT_ROW,
                                 "rl6_shm_reader_extract_empty_row_shape:" +
                                     std::to_string(c) + ":" +
                                     std::to_string(r));
                    return;
                }
                const Rl6CompactLayout layout =
                    rl6_compact_layout(meta.entity_count, meta.action_count);
                if (meta.payload_bytes != layout.payload_bytes ||
                    static_cast<uint64_t>(row_total) !=
                        static_cast<uint64_t>(layout.total_row_bytes)) {
                    record_error(
                        RL6_SHM_ERR_CORRUPT_ROW,
                        "rl6_shm_reader_extract_row_layout_mismatch:" +
                            std::to_string(c) + ":" + std::to_string(r));
                    return;
                }
                if (meta.generation != chunk.row_generations[r]) {
                    record_error(RL6_SHM_ERR_MISMATCH,
                                 "rl6_shm_reader_extract_generation_mismatch:" +
                                     std::to_string(c) + ":" +
                                     std::to_string(r));
                    return;
                }
                if ((meta.flags & RL6_ROW_FLAG_COMMITTED) == 0) {
                    record_error(RL6_SHM_ERR_CORRUPT_ROW,
                                 "rl6_shm_reader_extract_row_not_committed:" +
                                     std::to_string(c) + ":" +
                                     std::to_string(r));
                    return;
                }
                {
                    const uint64_t chunk_max_v =
                        chunk.max_policy_version >= chunk.policy_version
                            ? chunk.max_policy_version
                            : chunk.policy_version;
                    if (meta.policy_version < chunk.policy_version ||
                        meta.policy_version > chunk_max_v) {
                        record_error(RL6_SHM_ERR_CORRUPT_ROW,
                                     "rl6_shm_reader_extract_row_version_out_of_chunk_range:" +
                                         std::to_string(c) + ":" +
                                         std::to_string(r));
                        return;
                    }
                }
                if (meta.outcome_class >= RL6_OUTCOME_CLASSES ||
                    meta.ascension > 10) {
                    record_error(RL6_SHM_ERR_CORRUPT_ROW,
                                 "rl6_shm_reader_extract_row_enum_invalid:" +
                                     std::to_string(c) + ":" +
                                     std::to_string(r));
                    return;
                }
                const uint8_t *payload = row + sizeof(Rl6RowMeta);
                if (shm_crc32_ieee(payload, layout.payload_bytes) !=
                    meta.payload_crc32) {
                    record_error(
                        RL6_SHM_ERR_CORRUPT_ROW,
                        "rl6_shm_reader_extract_payload_crc_mismatch:" +
                            std::to_string(c) + ":" + std::to_string(r));
                    return;
                }
                const size_t i = static_cast<size_t>(out_index);
                out_ptrs->step[i] = static_cast<int64_t>(meta.step_index);
                out_ptrs->action[i] = static_cast<int64_t>(meta.action_index);
                out_ptrs->old_logp[i] = meta.old_logp;
                out_ptrs->reward[i] = meta.reward;
                out_ptrs->value[i] = meta.value;
                out_ptrs->hp_target[i] = meta.hp_target;
                out_ptrs->weight[i] = meta.weight;
                out_ptrs->outcome_class[i] =
                    static_cast<int64_t>(meta.outcome_class);
                out_ptrs->ascension[i] = static_cast<int64_t>(meta.ascension);
                out_ptrs->policy_version[i] =
                    static_cast<int64_t>(meta.policy_version);
                out_ptrs->flags[i] = static_cast<int64_t>(meta.flags);
                out_ptrs->entity_count[i] =
                    static_cast<int64_t>(meta.entity_count);
                out_ptrs->action_count[i] =
                    static_cast<int64_t>(meta.action_count);
                out_ptrs->snapshot_id[i] =
                    static_cast<int64_t>(meta.snapshot_id);
                out_ptrs->next_snapshot_id[i] =
                    static_cast<int64_t>(meta.next_snapshot_id);
                std::memcpy(out_ptrs->outcome_probs + i * RL6_OUTCOME_CLASSES,
                            payload + layout.off_outcome_probs,
                            RL6_OUTCOME_CLASSES * sizeof(float));
                out_ptrs->row_offsets[i] =
                    static_cast<int64_t>(monotonic_offset);
                out_ptrs->row_generations[i] = chunk.row_generations[r];
                ++out_index;
            }
        }
    };
    if (threads <= 1) {
        worker(0, num_chunks);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(threads - 1));
        for (int32_t t = 0; t < threads; ++t) {
            const int32_t c_begin = static_cast<int32_t>(
                (static_cast<int64_t>(num_chunks) * t) / threads);
            const int32_t c_end = static_cast<int32_t>(
                (static_cast<int64_t>(num_chunks) * (t + 1)) / threads);
            if (t == threads - 1) {
                worker(c_begin, c_end);
            } else {
                workers.emplace_back(worker, c_begin, c_end);
            }
        }
        for (std::thread &thread : workers) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }
    const int32_t err = first_error.load(std::memory_order_acquire);
    if (err != RL6_SHM_OK) {
        return fail(reader, err,
                    error_message.empty() ? "rl6_shm_reader_extract_failed"
                                          : error_message);
    }
    return static_cast<int32_t>(total_rows);
}

extern "C" int32_t rl6_shm_reader_gather_microbatch(
    void *handle,
    const uint64_t *row_offsets,
    const uint32_t *row_generations,
    int32_t rows,
    int32_t scene_len,
    int32_t action_len,
    const Rl6DenseBatchPtrs *out_ptrs,
    int32_t num_threads) {
    ShmReaderHandle *reader = static_cast<ShmReaderHandle *>(handle);
    if (reader == nullptr || row_offsets == nullptr ||
        row_generations == nullptr || rows <= 0 || scene_len <= 0 ||
        action_len <= 0 || !dense_ptrs_complete(out_ptrs)) {
        return fail(reader, RL6_SHM_ERR_INVALID,
                    "rl6_shm_reader_gather_invalid_arguments");
    }
    int32_t threads = num_threads <= 0 ? kDefaultGatherThreads : num_threads;
    if (threads > rows) {
        threads = rows;
    }
    if (threads < 1) {
        threads = 1;
    }
    std::atomic<int32_t> first_error{RL6_SHM_OK};
    std::atomic<bool> stop{false};
    std::mutex error_mu;
    std::string error_message;
    const Rl6DenseBatchPtrs &out = *out_ptrs;
    auto worker = [&](int32_t begin, int32_t end) {
        for (int32_t r = begin; r < end; ++r) {
            if (stop.load(std::memory_order_relaxed)) {
                return;
            }
            int32_t code = RL6_SHM_OK;
            std::string message;
            gather_one_row(reader, out, row_offsets[r], row_generations[r], r,
                           scene_len, action_len, &code, message);
            if (code != RL6_SHM_OK) {
                bool expected = false;
                if (stop.compare_exchange_strong(expected, true,
                                                 std::memory_order_acq_rel)) {
                    first_error.store(code, std::memory_order_release);
                    std::lock_guard<std::mutex> lock(error_mu);
                    if (error_message.empty()) {
                        error_message = message + ":" + std::to_string(r);
                    }
                }
                return;
            }
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads > 1 ? threads - 1 : 0));
    for (int32_t t = 0; t < threads; ++t) {
        const int32_t begin =
            static_cast<int32_t>((static_cast<int64_t>(rows) * t) / threads);
        const int32_t end = static_cast<int32_t>(
            (static_cast<int64_t>(rows) * (t + 1)) / threads);
        if (t == threads - 1) {
            worker(begin, end);
        } else {
            workers.emplace_back(worker, begin, end);
        }
    }
    for (std::thread &thread : workers) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    const int32_t error = first_error.load(std::memory_order_acquire);
    if (error != RL6_SHM_OK) {
        return fail(reader, error,
                    error_message.empty() ? "rl6_shm_reader_gather_failed"
                                          : error_message);
    }
    return RL6_SHM_OK;
}

extern "C" int32_t rl6_shm_reader_advance_consumed(
    void *handle,
    uint64_t consumed_seq,
    uint64_t safe_arena_tail) {
    ShmReaderHandle *reader = static_cast<ShmReaderHandle *>(handle);
    if (reader == nullptr) {
        return RL6_SHM_ERR_INVALID;
    }
    if (!reader->allow_consume_ack) {
        return fail(reader, RL6_SHM_ERR_READ_ONLY,
                    "rl6_shm_reader_advance_requires_allow_consume_ack");
    }
    const uint64_t write_seq =
        __atomic_load_n(&reader->header->write_chunk_seq, __ATOMIC_ACQUIRE);
    const uint64_t write_cursor =
        __atomic_load_n(&reader->header->arena_write_cursor, __ATOMIC_ACQUIRE);
    const uint64_t prev_seq =
        __atomic_load_n(&reader->header->consumed_chunk_seq, __ATOMIC_ACQUIRE);
    const uint64_t prev_tail =
        __atomic_load_n(&reader->header->arena_safe_tail, __ATOMIC_ACQUIRE);
    uint64_t clamped_seq = consumed_seq > write_seq ? write_seq : consumed_seq;
    if (clamped_seq < prev_seq) {
        clamped_seq = prev_seq;
    }
    uint64_t clamped_tail =
        safe_arena_tail > write_cursor ? write_cursor : safe_arena_tail;
    if (clamped_tail < prev_tail) {
        clamped_tail = prev_tail;
    }
    __atomic_store_n(&reader->header->consumed_chunk_seq, clamped_seq,
                     __ATOMIC_RELEASE);
    __atomic_store_n(&reader->header->arena_safe_tail, clamped_tail,
                     __ATOMIC_RELEASE);
    return RL6_SHM_OK;
}

extern "C" void rl6_shm_reader_close(void *handle) {
    destroy_handle(static_cast<ShmReaderHandle *>(handle));
}

extern "C" const char *rl6_shm_reader_last_error(void *handle) {
    ShmReaderHandle *reader = static_cast<ShmReaderHandle *>(handle);
    if (reader == nullptr) {
        return "";
    }
    return reader->last_error.c_str();
}
