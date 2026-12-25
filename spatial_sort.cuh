// Geniş faz: cisimleri ızgara hücrelerine yerleştiren uzamsal hash, hücrelerin Morton sırasına dizilmesi ve
// birbirine değebilecek çiftlerin bulunması.
#pragma once

#include "arena_allocator.cuh"

// Izgara her eksende 1024 hücredir. Anahtar, hücre koordinatlarının bitleri iç içe geçirilerek elde
// edilen 30 bitlik Morton kodudur (...z1 y1 x1 z0 y0 x0); uzayda yakın hücreler sırada da yakın durur.
constexpr uint32_t kGridCells = 1024;

// Her cisim için keys[i] = hücresinin Morton kodu ve order[i] = i yazar. origin ızgaranın alt köşesi,
// cell_size hücre kenarıdır.
//
// cell_size en büyük cismin çapından (2 * max_bound) en az %1 büyük olmalıdır; değilse hata döner. O zaman
// temas eden iki cismin hücreleri her eksende en fazla bir fark eder ve find_pairs'in 27 komşu hücreye
// bakması yeter. Izgaranın dışında kalan cisimler en yakın sınır hücresine yazılır; bu, komşuluğu bozmaz,
// yalnızca o hücreleri kalabalıklaştırır.
ARENA_API cudaError_t compute_spatial_hash(const Arena* arena, float origin_x, float origin_y,
                                           float origin_z, float cell_size);

// keys'i küçükten büyüğe sıralar ve order'ı birlikte taşır; durum dizileri (x, v, q, w) yerinde kalır.
// Sıralama kararlıdır: aynı hücredeki cisimler indeks sırasını korur. Sonuç bu yüzden yalnızca
// konumlara bağlıdır ve geri geçişte yeniden oynatılan adım, ileri geçişle aynı sırayı görür.
ARENA_API cudaError_t sort_morton_keys(const Arena* arena);

// Bir hücrede bundan çok cisim varsa find_pairs hata döndürür. Bu, ya bütün cisimlerin aynı yerde
// bırakıldığını ya da çok büyük bir cisim yüzünden hücrelerin aşırı büyüdüğünü gösterir; denenecek çift
// sayısı hücre doluluğunun karesiyle arttığı için arama ekran kartını kilitleyebilirdi.
constexpr uint32_t kMaxPerCell = 4096;

// Sınır küreleri kesişen her çifti bir kez pair_a ve pair_b'ye yazar, sayısını num_pairs'e koyar.
// sort_morton_keys'ten sonra çağrılır. Çiftlerin sırası yalnızca konumlara bağlıdır. max_pairs'e
// sığmazlarsa hiçbirini yazmadan hata döndürür.
ARENA_API cudaError_t find_pairs(Arena* arena);
