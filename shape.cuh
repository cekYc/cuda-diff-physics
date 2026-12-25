// Dışbükey şekiller. Bir şekil, köşelerinin dışbükey zarfının (çekirdek) yarıçap kadar şişirilmiş hâlidir:
// küre 1 köşe, kapsül 2 köşe, keskin kenarlı kutu 8 köşe ve sıfır yarıçaptır.
#pragma once

#include <cstdint>

constexpr uint32_t kMaxVertices = 32;
constexpr uint32_t kMaxFaces = 2 * kMaxVertices - 4;  // Euler: V köşeli zarfın en çok 2V - 4 yüzü
constexpr uint32_t kMaxEdges = 3 * kMaxVertices - 6;  // ve 3V - 6 kenarı olur
constexpr uint32_t kMaxFaceVertices = 2 * kMaxEdges;  // her kenar iki yüzdedir

struct alignas(128) Shape {
    float vx[kMaxVertices], vy[kMaxVertices], vz[kMaxVertices];  // cismin merkezine göre
    float nx[kMaxFaces], ny[kMaxFaces], nz[kMaxFaces];           // yüzlerin dış birim normalleri

    // f. yüzün köşeleri face_vertices[face_start[f] .. face_start[f + 1]), dışarıdan bakınca saat yönünün
    // tersine. Hacmi ve yüzeyi olmayan çekirdeğin (küre, kapsül) yüzü yoktur; düz bir levhanın iki yüzü vardır.
    uint8_t face_start[kMaxFaces + 1];
    uint8_t face_vertices[kMaxFaceVertices];

    uint8_t edges[kMaxEdges][2];  // kenarların iki ucu; birbirine paralel olanlardan yalnızca biri
    uint8_t num_vertices, num_faces, num_edges;

    float radius;
    float bound;  // cismin merkezinden en uzak noktasına uzaklık, yarıçap dahil
};
