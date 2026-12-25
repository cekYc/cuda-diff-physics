#include "arena_allocator.cuh"

#include <cstdio>
#include <type_traits>
#include <vector>

static thread_local char last_error[512];

cudaError_t cuda_check_failed(cudaError_t err, const char* expr, const char* file, int line) {
    std::snprintf(last_error, sizeof(last_error), "%s:%d: %s -> %s (%s)", file, line, expr,
                  cudaGetErrorName(err), cudaGetErrorString(err));
    // CUDA son hatayı okunana kadar saklar. Temizlenmezse burada bildirilen hata, sonradan başarıyla
    // çalışan bir kernel'in ardındaki CUDA_CHECK(cudaGetLastError()) satırında yeniden ortaya çıkar.
    cudaGetLastError();
    return err;
}

const char* arena_last_error() { return last_error; }

size_t arena_struct_bytes() { return sizeof(Arena); }

// Düzeni baştan sona bir kez yürür, işaretçileri base'e göre bağlar ve toplam boyutu döndürür.
// Ayırmadan önce yalnızca boyut için (base = 0), sonra gerçek adresle çağrılır; ikisi de aynı kod
// olduğu için ayrılan boyut ile ofsetler birbirinden ayrışamaz.
static size_t lay_out(Arena& a, uintptr_t base) {
    size_t offset = 0;
    auto take = [&](auto*& ptr, size_t count) {
        ptr = reinterpret_cast<std::decay_t<decltype(ptr)>>(base + offset);
        offset += count * sizeof(*ptr);
    };
    const size_t s = a.stride;  // size_t: aşağıdaki çarpımlar 32 bitte taşmasın
    take(a.x, 3 * s);
    take(a.v, 3 * s);
    take(a.q, 4 * s);
    take(a.w, 3 * s);
    take(a.adj_x, 3 * s);
    take(a.adj_v, 3 * s);
    take(a.adj_q, 4 * s);
    take(a.adj_w, 3 * s);
    take(a.checkpoints, kStateComponents * s * a.num_checkpoints);
    take(a.keys, s);
    take(a.order, s);
    take(a.sort_keys, s);
    take(a.sort_order, s);
    take(a.digit_counts, size_t{kRadixDigits} * a.num_tiles);
    take(a.digit_totals, kRadixDigits);

    const size_t p = a.pair_stride;
    take(a.shape, s);
    take(a.shapes, a.num_shapes);
    take(a.pair_a, p);
    take(a.pair_b, p);
    take(a.contact_count, p);
    take(a.contact_normal, 3 * p);
    take(a.contact_point, kMaxContacts * 3 * p);
    take(a.contact_depth, kMaxContacts * p);
    return offset;
}

static uint32_t round_up(uint32_t value, uint32_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

cudaError_t arena_create(Arena* arena, const ArenaConfig* config) {
    CUDA_CHECK_ARG(arena != nullptr && arena->base == nullptr);
    CUDA_CHECK_ARG(config != nullptr);
    const ArenaConfig& c = *config;
    CUDA_CHECK_ARG(c.num_bodies > 0);
    CUDA_CHECK_ARG(c.num_bodies <= (1u << 30));  // 4 * stride, kernel'lerdeki 32 bit indekse sığsın
    CUDA_CHECK_ARG(c.num_steps < UINT32_MAX);    // num_checkpoints'teki + 1 taşmasın
    CUDA_CHECK_ARG(c.checkpoint_interval > 0);
    CUDA_CHECK_ARG(c.num_shapes > 0);
    CUDA_CHECK_ARG(c.max_pairs > 0);
    CUDA_CHECK_ARG(c.max_pairs <= (1u << 28));  // 12 * pair_stride da öyle

    // cudaMalloc'un verdiği adres en az 256 bayta hizalıdır (CUDA C++ Best Practices Guide). stride'lar
    // 32 float'ın katı olunca havuzdaki her bileşen dizisi de 128 bayta hizalı başlar.
    constexpr uint32_t floats_per_line = kArenaAlignment / sizeof(float);

    Arena a;
    a.num_bodies = c.num_bodies;
    a.stride = round_up(c.num_bodies, floats_per_line);
    a.num_checkpoints = c.num_steps / c.checkpoint_interval + 1;
    a.checkpoint_interval = c.checkpoint_interval;
    a.num_tiles = round_up(c.num_bodies, kSortTile) / kSortTile;
    a.num_shapes = c.num_shapes;
    a.max_pairs = c.max_pairs;
    a.pair_stride = round_up(c.max_pairs, floats_per_line);

    // Toplam boyut 64 bitte taşmasın.
    const size_t state_bytes = size_t{kStateComponents} * a.stride * sizeof(float);
    CUDA_CHECK_ARG(a.num_checkpoints <= SIZE_MAX / 2 / state_bytes);
    a.total_bytes = lay_out(a, 0);

    // Windows'ta VRAM ayırmaları sistemin commit sınırından da düşer ve sürücü, VRAM'e sığmayanı
    // sistem belleğine taşırabilir. Sığmayacak havuzu denemek diğer programları belleksiz bırakabilir.
    size_t free_bytes = 0, device_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &device_bytes));
    if (a.total_bytes > free_bytes) {
        char reason[96];
        std::snprintf(reason, sizeof(reason), "arena needs %zu MiB, only %zu MiB of VRAM is free",
                      a.total_bytes >> 20, free_bytes >> 20);
        return cuda_check_failed(cudaErrorMemoryAllocation, reason, __FILE__, __LINE__);
    }

    CUDA_CHECK(cudaMalloc(&a.base, a.total_bytes));
    // cudaMalloc belleği temizlemez; adjoint'ler üzerine toplanarak biriktiği için sıfırdan başlamalı.
    CUDA_CHECK_OR(cudaMemset(a.base, 0, a.total_bytes), cudaFree(a.base));
    lay_out(a, reinterpret_cast<uintptr_t>(a.base));

    // Sıfır kuaterniyon bir dönüş değildir; cisimler dönmemiş olarak başlar.
    const std::vector<float> ones(a.stride, 1.0f);
    CUDA_CHECK_OR(cudaMemcpy(a.q + 3 * size_t{a.stride}, ones.data(), ones.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  cudaFree(a.base));

    *arena = a;
    return cudaSuccess;
}

cudaError_t arena_destroy(Arena* arena) {
    CUDA_CHECK_ARG(arena != nullptr);
    CUDA_CHECK(cudaFree(arena->base));
    *arena = Arena{};
    return cudaSuccess;
}

static bool contains(const Arena& a, const void* ptr, size_t bytes) {
    // ptr tabandan küçükse çıkarma çok büyük bir sayıya sarar ve ilk karşılaştırmada elenir.
    const size_t offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(a.base);
    return offset <= a.total_bytes && bytes <= a.total_bytes - offset;
}

cudaError_t arena_read(const Arena* arena, void* host_dst, const void* device_src, size_t bytes) {
    CUDA_CHECK_ARG(arena != nullptr && contains(*arena, device_src, bytes));
    CUDA_CHECK(cudaMemcpy(host_dst, device_src, bytes, cudaMemcpyDeviceToHost));
    return cudaSuccess;
}

cudaError_t arena_write(const Arena* arena, void* device_dst, const void* host_src, size_t bytes) {
    CUDA_CHECK_ARG(arena != nullptr && contains(*arena, device_dst, bytes));
    CUDA_CHECK(cudaMemcpy(device_dst, host_src, bytes, cudaMemcpyHostToDevice));
    return cudaSuccess;
}
