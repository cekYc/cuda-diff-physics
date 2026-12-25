// Faz 1: tek cudaMalloc'tan oluşan bellek havuzu ve havuza bağlı SoA işaretçileri.
#pragma once

#include <cuda_runtime.h>

#include "shape.cuh"

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define ARENA_API extern "C" __declspec(dllexport)
#else
#define ARENA_API extern "C" __attribute__((visibility("default")))
#endif

// ---- Hata kontrolü ------------------------------------------------------------------------------

// Hatayı arena_last_error() için kaydeder ve err'i geri döndürür.
cudaError_t cuda_check_failed(cudaError_t err, const char* expr, const char* file, int line);

// Çağrı başarısızsa cleanup'ı çalıştırır ve hata kodunu bulunulan fonksiyondan döndürür.
// Kütüphane Python sürecinin içinde çalıştığı için exit()/abort() kullanılmaz.
#define CUDA_CHECK_OR(call, cleanup)                                             \
    do {                                                                         \
        const cudaError_t cuda_check_err = (call);                               \
        if (cuda_check_err != cudaSuccess) {                                     \
            cleanup;                                                             \
            return cuda_check_failed(cuda_check_err, #call, __FILE__, __LINE__); \
        }                                                                        \
    } while (0)

// Kernel başlattıktan sonra: CUDA_CHECK(cudaGetLastError());
#define CUDA_CHECK(call) CUDA_CHECK_OR(call, (void)0)

// Argüman denetimi: koşul sağlanmıyorsa cudaErrorInvalidValue döndürür.
#define CUDA_CHECK_ARG(cond)                                                            \
    do {                                                                                \
        if (!(cond))                                                                    \
            return cuda_check_failed(cudaErrorInvalidValue, #cond, __FILE__, __LINE__); \
    } while (0)

// ---- Bellek düzeni ------------------------------------------------------------------------------

// 128 bayt = 32 float = bir warp'ın ardışık erişimi. Her bileşen dizisi bu sınırda başlar.
constexpr size_t kArenaAlignment = 128;

constexpr uint32_t kStateComponents = 3 + 3 + 4 + 3;  // x, v, q, w

// Radix sıralamanın boyutları (spatial_sort.cu); sayaç tablosu bunlara göre ayrılır.
constexpr uint32_t kRadixDigits = 256;  // geçiş başına 8 bit
constexpr uint32_t kSortTile = 4096;    // bir thread block'un işlediği cisim sayısı

constexpr uint32_t kMaxContacts = 4;  // bir çiftin en fazla temas noktası sayısı

// Havuzun sahibi ve kernel'lere değerle geçirilebilen görünümü. Diziler havuzda buradaki sırayla,
// aralarında boşluk olmadan durur:
//
//   i. cismin c. bileşeni:  x[c * stride + i]
//   j. checkpoint:          checkpoints + size_t(j) * kStateComponents * stride
//
// Checkpoint'in içi canlı durumla aynı düzendedir (x, v, q, w); kaydetmek de yüklemek de tek bir
// kopyadır. j. checkpoint, j * checkpoint_interval adım sonraki durumu tutar. 0. checkpoint başlangıç
// durumudur; o olmadan geri geçiş ilk aralığı yeniden oynatamaz.
//
// engine.py bu yapıyı ctypes ile tekrarlar; alan eklerken ikisini birlikte değiştirin.
struct Arena {
    float* x = nullptr;  // [3][stride] konum
    float* v = nullptr;  // [3][stride] çizgisel hız
    float* q = nullptr;  // [4][stride] yönelim, birim kuaterniyon (x, y, z, w); w skaler
    float* w = nullptr;  // [3][stride] açısal hız

    float* adj_x = nullptr;  // adjoint'ler karşılıklarıyla aynı boyutta
    float* adj_v = nullptr;
    float* adj_q = nullptr;
    float* adj_w = nullptr;

    float* checkpoints = nullptr;  // [num_checkpoints][kStateComponents][stride]

    // Morton sırası (spatial_sort.cuh). Konumlardan yeniden hesaplanabildiği için checkpoint'e girmez.
    uint32_t* keys = nullptr;          // [stride] Morton anahtarları
    uint32_t* order = nullptr;         // [stride] sıralamadan sonra order[k], sıradaki k. cisimdir
    uint32_t* sort_keys = nullptr;     // [stride] sıralamanın ara tamponları
    uint32_t* sort_order = nullptr;    // [stride]
    uint32_t* digit_counts = nullptr;  // [kRadixDigits][num_tiles]
    uint32_t* digit_totals = nullptr;  // [kRadixDigits]

    // Şekiller ve temaslar (contact.cuh). Temaslar da her adımda yeniden hesaplanır.
    uint32_t* shape = nullptr;          // [stride] i. cismin şekli shapes[shape[i]]'dir
    Shape* shapes = nullptr;            // [num_shapes]
    uint32_t* pair_a = nullptr;         // [pair_stride] sınır küreleri kesişen çiftler, pair_a < pair_b
    uint32_t* pair_b = nullptr;         // [pair_stride]
    uint32_t* contact_count = nullptr;  // [pair_stride] çiftin temas noktası sayısı, 0 ile kMaxContacts arası
    float* contact_normal = nullptr;    // [3][pair_stride] pair_a'dan pair_b'ye birim vektör
    float* contact_point = nullptr;     // [kMaxContacts][3][pair_stride] dünya eksenlerinde, pair_a'nın
                                        // merkezine göre; örtüşen bölgenin normal boyunca ortası
    float* contact_depth = nullptr;     // [kMaxContacts][pair_stride] girişme derinliği, > 0

    void* base = nullptr;  // cudaMalloc'un döndürdüğü adres
    size_t total_bytes = 0;
    uint32_t num_bodies = 0;
    uint32_t stride = 0;           // num_bodies, 32'nin katına yuvarlanmış
    uint32_t num_checkpoints = 0;  // num_steps / checkpoint_interval + 1
    uint32_t checkpoint_interval = 0;
    uint32_t num_tiles = 0;  // num_bodies / kSortTile, yukarı yuvarlanmış
    uint32_t num_shapes = 0;
    uint32_t max_pairs = 0;
    uint32_t pair_stride = 0;  // max_pairs, 32'nin katına yuvarlanmış
    uint32_t num_pairs = 0;    // find_pairs'in son bulduğu çift sayısı
    float max_bound = 0;       // tanımlanan şekillerin en büyük sınır yarıçapı
};

struct ArenaConfig {
    uint32_t num_bodies;
    uint32_t num_steps;
    uint32_t checkpoint_interval;
    uint32_t num_shapes;
    uint32_t max_pairs;  // find_pairs'in bir adımda bulabileceği en fazla çift
};

// ---- C arayüzü (ctypes) -------------------------------------------------------------------------
// Hepsi başarıda cudaSuccess (0) döndürür; hatanın ayrıntısı arena_last_error()'dadır.

// Havuzu ayırır, işaretçileri bağlar ve her şeyi sıfırlar; yalnızca yönelimler birim (0, 0, 0, 1) başlar.
// *arena boş (Arena{}) olmalıdır. Havuz boş VRAM'e sığmıyorsa ayırmayı denemeden
// cudaErrorMemoryAllocation döndürür.
ARENA_API cudaError_t arena_create(Arena* arena, const ArenaConfig* config);

// Havuzu geri verir ve *arena'yı boşaltır. Boş bir arena için etkisizdir.
ARENA_API cudaError_t arena_destroy(Arena* arena);

// GPU'dan / GPU'ya kopyalar. Aralık havuzun dışına taşıyorsa hiçbir şey kopyalamadan hata döndürür.
ARENA_API cudaError_t arena_read(const Arena* arena, void* host_dst, const void* device_src,
                                 size_t bytes);
ARENA_API cudaError_t arena_write(const Arena* arena, void* device_dst, const void* host_src,
                                  size_t bytes);

// Çağıran iş parçacığındaki son hatanın açıklaması.
ARENA_API const char* arena_last_error();

// sizeof(Arena). engine.py, eski bir derlemeyle çalışmamak için kendi yapısıyla karşılaştırır.
ARENA_API size_t arena_struct_bytes();
