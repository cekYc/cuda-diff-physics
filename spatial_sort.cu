#include "spatial_sort.cuh"

#include <cstdio>
#include <utility>

constexpr uint32_t kLanes = 32;                 // warp genişliği
constexpr uint32_t kBlock = 256;                // thread block genişliği
constexpr uint32_t kWarps = kBlock / kLanes;    // bloktaki warp sayısı
constexpr uint32_t kRows = kSortTile / kBlock;  // bir warp'ın art arda işlediği 32'lik satır sayısı
constexpr uint32_t kRadixBits = 8;

// Blokta her iş parçacığı bir basamağın sayacına bakar.
static_assert(kBlock == kRadixDigits && kRadixDigits == 1u << kRadixBits, "");
// Geçiş sayısı çift olduğu için sonuç, başladığı yerde (keys ve order) kalır.
static_assert(32 / kRadixBits % 2 == 0, "");

// ---- Önek toplamı -------------------------------------------------------------------------------

// Toplamlar burada doyar, başa sarmaz: find_pairs aşırı kalabalık bir sahneyi küçük bir sayı sanmasın.
constexpr uint32_t kSaturated = 0x7FFFFFFF;

static __device__ uint32_t add(uint32_t a, uint32_t b) { return min(a + b, kSaturated); }

// Blokta kendinden önceki iş parçacıklarının value toplamını döndürür; *total bloğun toplamıdır.
static __device__ uint32_t exclusive_scan(uint32_t value, uint32_t* warp_sums, uint32_t* total) {
    const uint32_t lane = threadIdx.x % kLanes, warp = threadIdx.x / kLanes;
    uint32_t sum = value;
    for (uint32_t step = 1; step < kLanes; step *= 2) {
        const uint32_t left = __shfl_up_sync(0xFFFFFFFF, sum, step);
        if (lane >= step) sum = add(sum, left);
    }
    if (lane == kLanes - 1) warp_sums[warp] = sum;
    __syncthreads();
    uint32_t before = sum - value;
    *total = 0;
    for (uint32_t w = 0; w < kWarps; ++w) {
        if (w < warp) before = add(before, warp_sums[w]);
        *total = add(*total, warp_sums[w]);
    }
    __syncthreads();  // sonraki çağrı warp_sums'ın üzerine yazabilsin
    return before;
}

// Her blok, columns uzunluğundaki bir satırın sayılarını kendinden öncekilerin toplamına çevirir ve
// satırın toplamını totals'a yazar.
static __global__ void scan_rows(uint32_t* counts, uint32_t columns, uint32_t* totals) {
    __shared__ uint32_t warp_sums[kWarps];
    uint32_t* row = counts + blockIdx.x * columns;
    uint32_t before = 0;  // önceki turlarda işlenen sütunların toplamı
    for (uint32_t first = 0; first < columns; first += kBlock) {
        const uint32_t column = first + threadIdx.x;
        const bool valid = column < columns;
        uint32_t total;
        const uint32_t offset = exclusive_scan(valid ? row[column] : 0, warp_sums, &total);
        if (valid) row[column] = add(before, offset);
        before = add(before, total);
    }
    if (threadIdx.x == 0) totals[blockIdx.x] = before;
}

// ---- Uzamsal hash -------------------------------------------------------------------------------

// 10 bitin arasına ikişer boş bit açar: dcba -> d00c00b00a
static __device__ uint32_t spread_bits(uint32_t v) {
    v = (v | v << 16) & 0x030000FF;
    v = (v | v << 8) & 0x0300F00F;
    v = (v | v << 4) & 0x030C30C3;
    v = (v | v << 2) & 0x09249249;
    return v;
}

static __device__ uint32_t morton(uint32_t x, uint32_t y, uint32_t z) {
    return spread_bits(x) | spread_bits(y) << 1 | spread_bits(z) << 2;
}

static __device__ uint32_t cell_of(float position, float origin, float cells_per_unit) {
    // Izgaranın dışını sınıra çeker. fmaxf NaN yerine 0 verdiği için bozuk bir konum da ızgarada kalır.
    const float cell = fmaxf((position - origin) * cells_per_unit, 0.0f);
    return static_cast<uint32_t>(fminf(cell, kGridCells - 1.0f));
}

static __global__ void hash_bodies(Arena a, float3 origin, float cells_per_unit) {
    const uint32_t i = blockIdx.x * kBlock + threadIdx.x;
    if (i >= a.num_bodies) return;
    const uint32_t cx = cell_of(a.x[i], origin.x, cells_per_unit);
    const uint32_t cy = cell_of(a.x[a.stride + i], origin.y, cells_per_unit);
    const uint32_t cz = cell_of(a.x[2 * a.stride + i], origin.z, cells_per_unit);
    a.keys[i] = morton(cx, cy, cz);
    a.order[i] = i;
}

cudaError_t compute_spatial_hash(const Arena* arena, float origin_x, float origin_y, float origin_z,
                                 float cell_size) {
    CUDA_CHECK_ARG(arena != nullptr && arena->base != nullptr);
    CUDA_CHECK_ARG(cell_size > 0);
    CUDA_CHECK_ARG(cell_size >= 1.01f * 2 * arena->max_bound);
    const float3 origin = make_float3(origin_x, origin_y, origin_z);
    hash_bodies<<<(arena->num_bodies + kBlock - 1) / kBlock, kBlock>>>(*arena, origin, 1.0f / cell_size);
    CUDA_CHECK(cudaGetLastError());
    return cudaSuccess;
}

// ---- Radix sıralama -----------------------------------------------------------------------------
//
// Düşük basamaktan yükseğe (LSD) kararlı sıralama. Girdi kSortTile'lık parçalara bölünür ve her 8
// bitlik geçiş üç kernel'le yapılır:
//   count_digits  her parçada hangi basamaktan kaç tane olduğunu sayar,
//   scan_rows     bu sayıları her basamak için parçalar boyunca toplayıp ofsete çevirir,
//   scatter       her anahtarı çıktıdaki yerine yazar: küçük basamakların toplamı + aynı basamağın
//                 önceki parçalardaki sayısı + parça içindeki sırası.

static __device__ uint32_t digit_of(uint32_t key, uint32_t shift) {
    return key >> shift & (kRadixDigits - 1);
}

static __global__ void count_digits(Arena a, const uint32_t* keys, uint32_t shift) {
    __shared__ uint32_t counts[kRadixDigits];
    counts[threadIdx.x] = 0;
    __syncthreads();
    const uint32_t first = blockIdx.x * kSortTile;
    const uint32_t end = min(first + kSortTile, a.num_bodies);
    for (uint32_t i = first + threadIdx.x; i < end; i += kBlock)
        atomicAdd(&counts[digit_of(keys[i], shift)], 1u);
    __syncthreads();
    a.digit_counts[threadIdx.x * a.num_tiles + blockIdx.x] = counts[threadIdx.x];
}

static __global__ void scatter(Arena a, const uint32_t* keys, const uint32_t* order,
                               uint32_t* keys_out, uint32_t* order_out, uint32_t shift) {
    // Önce her warp'ın basamak sayıları, sonra her (warp, basamak) çiftinin parça içindeki başlangıcı.
    __shared__ uint32_t table[kWarps][kRadixDigits];
    __shared__ uint32_t to_output[kRadixDigits];  // basamağın çıktıdaki yeri - parça içindeki yeri
    __shared__ uint32_t sorted[kSortTile];        // basamağa göre dizilmiş parça
    __shared__ uint32_t warp_sums[kWarps];
    const uint32_t lane = threadIdx.x % kLanes, warp = threadIdx.x / kLanes;
    for (uint32_t w = 0; w < kWarps; ++w) table[w][threadIdx.x] = 0;
    __syncthreads();

    // Warp'lar parçayı art arda kRows * 32 anahtarlık dilimlere böler; (warp, satır, lane) sırası
    // girdinin sırasıdır. rank, anahtarın kendi warp'ında aynı basamaktan kaçıncı olduğudur.
    const uint32_t tile = blockIdx.x * kSortTile;
    const uint32_t first = tile + warp * kRows * kLanes + lane;
    uint32_t key[kRows], rank[kRows];
    for (uint32_t r = 0; r < kRows; ++r) {
        const uint32_t i = first + r * kLanes;
        // Dizinin sonunu aşan yerler son basamaktan sayılır. Gerçek anahtarların hepsinden sonra
        // geldikleri için dizilmiş parçanın sonunda toplanırlar ve aşağıda yazılmazlar.
        key[r] = i < a.num_bodies ? keys[i] : 0xFFFFFFFF;
        const uint32_t digit = digit_of(key[r], shift);
        const uint32_t same = __match_any_sync(0xFFFFFFFF, digit);
        const uint32_t same_before = same & ((1u << lane) - 1);
        rank[r] = table[warp][digit] + __popc(same_before);
        __syncwarp();
        if (same_before == 0) table[warp][digit] += __popc(same);  // her basamak için tek lane yazar
        __syncwarp();
    }
    __syncthreads();

    const uint32_t digit = threadIdx.x;
    uint32_t count = 0, total;
    for (uint32_t w = 0; w < kWarps; ++w) count += table[w][digit];
    uint32_t start = exclusive_scan(count, warp_sums, &total);
    to_output[digit] = exclusive_scan(a.digit_totals[digit], warp_sums, &total) +
                       a.digit_counts[digit * a.num_tiles + blockIdx.x] - start;
    for (uint32_t w = 0; w < kWarps; ++w) {
        const uint32_t in_warp = table[w][digit];
        table[w][digit] = start;
        start += in_warp;
    }
    __syncthreads();

    // Anahtarları doğrudan yerlerine yazmak her birini belleğin ayrı bir köşesine gönderirdi. Parça önce
    // paylaşılan bellekte dizilince komşu iş parçacıkları bitişik adreslere yazar; RTX 3060'ta 1 milyon
    // cisimde sıralamayı yaklaşık 3 kat hızlandırdı.
    for (uint32_t r = 0; r < kRows; ++r) {
        rank[r] += table[warp][digit_of(key[r], shift)];
        sorted[rank[r]] = key[r];
    }
    __syncthreads();
    const uint32_t valid = min(kSortTile, a.num_bodies - tile);
    uint32_t to[kRows];
    for (uint32_t r = 0, p = threadIdx.x; p < valid; ++r, p += kBlock) {
        to[r] = p + to_output[digit_of(sorted[p], shift)];
        keys_out[to[r]] = sorted[p];
    }
    __syncthreads();

    // Aynı yolu order için yinele.
    for (uint32_t r = 0; r < kRows; ++r) {
        const uint32_t i = first + r * kLanes;
        if (i < a.num_bodies) sorted[rank[r]] = order[i];
    }
    __syncthreads();
    for (uint32_t r = 0, p = threadIdx.x; p < valid; ++r, p += kBlock) order_out[to[r]] = sorted[p];
}

cudaError_t sort_morton_keys(const Arena* arena) {
    CUDA_CHECK_ARG(arena != nullptr && arena->base != nullptr);
    const Arena& a = *arena;
    uint32_t *keys = a.keys, *keys_out = a.sort_keys;
    uint32_t *order = a.order, *order_out = a.sort_order;
    for (uint32_t shift = 0; shift < 32; shift += kRadixBits) {
        count_digits<<<a.num_tiles, kBlock>>>(a, keys, shift);
        scan_rows<<<kRadixDigits, kBlock>>>(a.digit_counts, a.num_tiles, a.digit_totals);
        scatter<<<a.num_tiles, kBlock>>>(a, keys, order, keys_out, order_out, shift);
        CUDA_CHECK(cudaGetLastError());
        std::swap(keys, keys_out);
        std::swap(order, order_out);
    }
    return cudaSuccess;
}

// ---- Komşu çiftler ------------------------------------------------------------------------------

// spread_bits'in tersi: d00c00b00a -> dcba
static __device__ uint32_t compact_bits(uint32_t v) {
    v &= 0x09249249;
    v = (v | v >> 2) & 0x030C30C3;
    v = (v | v >> 4) & 0x0300F00F;
    v = (v | v >> 8) & 0x030000FF;
    return (v | v >> 16) & 0x000003FF;
}

// Sıralı dizide key'den küçük olmayan ilk elemanın yeri.
static __device__ uint32_t lower_bound(const uint32_t* keys, uint32_t n, uint32_t key) {
    uint32_t low = 0, high = n;
    while (low < high) {
        const uint32_t middle = (low + high) / 2;
        if (keys[middle] < key) low = middle + 1;
        else high = middle;
    }
    return low;
}

// Sıradaki k. cisim i olsun; sınır küresi i'ninkiyle kesişen her j için visit(i, j)'yi çağırır. Her çift
// bir kez gelsin diye kendi hücresinde yalnızca sonrakilere, komşularda yalnızca "ileri" 13 hücreye bakar.
template <class Visit>
static __device__ void for_each_neighbour(const Arena& a, uint32_t k, Visit visit) {
    const uint32_t i = a.order[k], key = a.keys[k];
    const float x = a.x[i], y = a.x[a.stride + i], z = a.x[2 * a.stride + i];
    const float bound = a.shapes[a.shape[i]].bound;

    auto visit_cell = [&](uint32_t cell, uint32_t from) {
        for (uint32_t n = from; n < a.num_bodies && a.keys[n] == cell; ++n) {
            const uint32_t j = a.order[n];
            const float dx = a.x[j] - x, dy = a.x[a.stride + j] - y, dz = a.x[2 * a.stride + j] - z;
            const float reach = bound + a.shapes[a.shape[j]].bound;
            if (dx * dx + dy * dy + dz * dz < reach * reach) visit(i, j);
        }
    };

    visit_cell(key, k + 1);
    const uint32_t cx = compact_bits(key), cy = compact_bits(key >> 1), cz = compact_bits(key >> 2);
    for (uint32_t m = 14; m < 27; ++m) {  // 27 komşudan ortadakinin (13) ardından gelenler
        // -1 + 0 büyük bir sayıya sarar ve ızgara dışı sayılıp elenir.
        const uint32_t x1 = cx + m % 3 - 1, y1 = cy + m / 3 % 3 - 1, z1 = cz + m / 9 - 1;
        if (x1 >= kGridCells || y1 >= kGridCells || z1 >= kGridCells) continue;
        const uint32_t cell = morton(x1, y1, z1);
        visit_cell(cell, lower_bound(a.keys, a.num_bodies, cell));
    }
}

// Sıralamanın tamponları artık boştur: sort_keys cisim başına çift sayısını, digit_counts blok başına
// toplamı tutar.
static __global__ void count_pairs(Arena a) {
    __shared__ uint32_t warp_sums[kWarps];
    const uint32_t k = blockIdx.x * kBlock + threadIdx.x;
    uint32_t count = 0, total;
    if (k < a.num_bodies) {
        const bool crowded = k + kMaxPerCell < a.num_bodies && a.keys[k + kMaxPerCell] == a.keys[k];
        if (crowded) count = kSaturated;
        else for_each_neighbour(a, k, [&](uint32_t, uint32_t) { ++count; });
        a.sort_keys[k] = count;
    }
    exclusive_scan(count, warp_sums, &total);
    if (threadIdx.x == 0) a.digit_counts[blockIdx.x] = total;
}

static __global__ void write_pairs(Arena a) {
    __shared__ uint32_t warp_sums[kWarps];
    const uint32_t k = blockIdx.x * kBlock + threadIdx.x;
    const bool valid = k < a.num_bodies;
    uint32_t total;
    uint32_t to = a.digit_counts[blockIdx.x] + exclusive_scan(valid ? a.sort_keys[k] : 0, warp_sums, &total);
    if (!valid) return;
    for_each_neighbour(a, k, [&](uint32_t i, uint32_t j) {
        a.pair_a[to] = min(i, j);
        a.pair_b[to] = max(i, j);
        ++to;
    });
}

cudaError_t find_pairs(Arena* arena) {
    CUDA_CHECK_ARG(arena != nullptr && arena->base != nullptr);
    Arena& a = *arena;
    a.num_pairs = 0;
    const uint32_t blocks = (a.num_bodies + kBlock - 1) / kBlock;
    count_pairs<<<blocks, kBlock>>>(a);
    scan_rows<<<1, kBlock>>>(a.digit_counts, blocks, a.digit_totals);
    CUDA_CHECK(cudaGetLastError());
    uint32_t total = 0;
    CUDA_CHECK(cudaMemcpy(&total, a.digit_totals, sizeof(total), cudaMemcpyDeviceToHost));

    char reason[96];
    if (total == kSaturated) {
        std::snprintf(reason, sizeof(reason), "more than %u bodies share a grid cell", kMaxPerCell);
        return cuda_check_failed(cudaErrorInvalidValue, reason, __FILE__, __LINE__);
    }
    if (total > a.max_pairs) {
        std::snprintf(reason, sizeof(reason), "found %u pairs, max_pairs is %u", total, a.max_pairs);
        return cuda_check_failed(cudaErrorInvalidValue, reason, __FILE__, __LINE__);
    }
    if (total > 0) write_pairs<<<blocks, kBlock>>>(a);
    CUDA_CHECK(cudaGetLastError());
    a.num_pairs = total;
    return cudaSuccess;
}
