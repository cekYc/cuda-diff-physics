// Dar faz: find_pairs'in bulduğu çiftlerde GJK ve EPA ile temas normali, girişme derinliği ve temas noktaları.
#pragma once

#include "arena_allocator.cuh"

// index numaralı şekli tanımlar: count tane (x, y, z) köşenin dışbükey zarfı, radius kadar şişirilmiş.
// Köşeler cismin kütle merkezine göredir ve sıraları önemsizdir.
//
//   küre    tek köşe (0, 0, 0) ve yarıçap
//   kapsül  iki uç ve yarıçap
//   kutu    8 köşe, radius = 0
//
// max_bound'u büyütebilir, bu yüzden compute_spatial_hash'ten önce çağrılmalıdır.
ARENA_API cudaError_t set_shape(Arena* arena, uint32_t index, const float* vertices, uint32_t count,
                                float radius);

// find_pairs'in bulduğu her çift için contact_* dizilerini doldurur. Değmeyen çiftin contact_count'u 0'dır.
// Normal, B'yi en az kaydırarak ayıran yöndür. Düz yüzeyler birbirine değiyorsa en fazla kMaxContacts nokta,
// diğer durumlarda tek nokta bulunur; her noktanın derinliği kendi yerinde ölçülür.
ARENA_API cudaError_t compute_contacts(const Arena* arena);
