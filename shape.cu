// Şekil hazırlığı: köşelerin dışbükey zarfının yüzlerini ve kenarlarını CPU'da bir kez bulur, şekli GPU'ya yazar.
#include "contact.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

struct Vec {
    double x, y, z;
};
Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec operator*(double s, Vec a) { return {s * a.x, s * a.y, s * a.z}; }
double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec cross(Vec a, Vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double length(Vec a) { return std::sqrt(dot(a, a)); }

// Aynı düzlemdeki köşelerin dışbükey çokgeni, normal'in ucundan bakınca saat yönünün tersine. Kenarların
// üstünde ya da içeride kalan köşeler atlanır.
std::vector<uint8_t> outline(const std::vector<Vec>& v, const std::vector<uint8_t>& face, Vec normal, double eps) {
    uint8_t start = face[0];
    for (uint8_t i : face)  // herhangi bir yönde en uçtaki köşe çokgenin köşesidir
        if (v[i].x < v[start].x - eps ||
            (v[i].x < v[start].x + eps &&
             (v[i].y < v[start].y - eps || (v[i].y < v[start].y + eps && v[i].z < v[start].z))))
            start = i;
    std::vector<uint8_t> polygon;
    uint8_t at = start;
    do {
        polygon.push_back(at);
        // Diğer bütün köşeleri solunda bırakan köşeye geç.
        uint8_t next = at;
        for (uint8_t i : face) {
            const Vec e = v[i] - v[at];
            if (length(e) <= eps) continue;
            const Vec best = v[next] - v[at];
            const double right = next == at ? 1 : -dot(cross(best, e), normal) / length(best);
            if (right > eps || (right > -eps && length(e) > length(best))) next = i;
        }
        at = next;
    } while (length(v[at] - v[start]) > eps && polygon.size() < face.size());  // aynı yerde iki köşe olabilir
    return polygon;
}

// En fazla 32 köşe olduğu için her üçlünün düzlemini denemek yeter: bütün köşeler bir yanındaysa yüzdür.
void find_faces(Shape& s, const std::vector<Vec>& v) {
    double size = 0;
    for (const Vec& p : v) size = std::max(size, length(p - v[0]));
    const double eps = 1e-5 * size;  // düzlemden bu kadar sapan köşe düzlemde sayılır

    auto add_face = [&](Vec normal, const std::vector<uint8_t>& on_plane) {
        for (uint32_t f = 0; f < s.num_faces; ++f)
            if (dot(normal, {s.nx[f], s.ny[f], s.nz[f]}) > 1 - 1e-6) return;  // başka bir üçlüden bulundu
        const std::vector<uint8_t> polygon = outline(v, on_plane, normal, eps);
        const uint32_t start = s.face_start[s.num_faces];
        if (polygon.size() < 3 || s.num_faces == kMaxFaces || start + polygon.size() > kMaxFaceVertices) return;
        s.nx[s.num_faces] = static_cast<float>(normal.x);
        s.ny[s.num_faces] = static_cast<float>(normal.y);
        s.nz[s.num_faces] = static_cast<float>(normal.z);
        std::copy(polygon.begin(), polygon.end(), s.face_vertices + start);
        s.face_start[++s.num_faces] = static_cast<uint8_t>(start + polygon.size());
    };

    for (size_t i = 0; i < v.size(); ++i)
        for (size_t j = i + 1; j < v.size(); ++j)
            for (size_t k = j + 1; k < v.size(); ++k) {
                Vec normal = cross(v[j] - v[i], v[k] - v[i]);
                const double area = length(normal);
                if (area <= eps * size) continue;
                normal = (1 / area) * normal;
                bool above = false, below = false;
                std::vector<uint8_t> on_plane;
                for (size_t l = 0; l < v.size(); ++l) {
                    const double height = dot(normal, v[l] - v[i]);
                    if (height > eps) above = true;
                    else if (height < -eps) below = true;
                    else on_plane.push_back(static_cast<uint8_t>(l));
                }
                if (!above) add_face(normal, on_plane);
                if (!below) add_face(-1.0 * normal, on_plane);
            }
}

// Yüzleri çevreleyen kenarlar. Temas aramasında kenarın yalnızca yönü kullanıldığı için paraleller elenir.
void find_edges(Shape& s, const std::vector<Vec>& v) {
    auto add_edge = [&](uint8_t i, uint8_t j) {
        const Vec e = v[j] - v[i];
        for (uint32_t k = 0; k < s.num_edges; ++k) {
            const Vec other = v[s.edges[k][1]] - v[s.edges[k][0]];
            if (length(cross(e, other)) <= 1e-5 * length(e) * length(other)) return;
        }
        s.edges[s.num_edges][0] = i;
        s.edges[s.num_edges++][1] = j;
    };
    if (v.size() == 2 && length(v[1] - v[0]) > 0) add_edge(0, 1);
    for (uint32_t f = 0; f < s.num_faces; ++f) {
        uint8_t from = s.face_vertices[s.face_start[f + 1] - 1];
        for (uint32_t k = s.face_start[f]; k < s.face_start[f + 1]; ++k) {
            add_edge(from, s.face_vertices[k]);
            from = s.face_vertices[k];
        }
    }
}

}  // namespace

cudaError_t set_shape(Arena* arena, uint32_t index, const float* vertices, uint32_t count, float radius) {
    CUDA_CHECK_ARG(arena != nullptr && arena->base != nullptr);
    CUDA_CHECK_ARG(index < arena->num_shapes);
    CUDA_CHECK_ARG(vertices != nullptr && count > 0 && count <= kMaxVertices);
    CUDA_CHECK_ARG(radius >= 0);

    Shape s = {};
    std::vector<Vec> v;
    double reach = 0;
    for (uint32_t i = 0; i < count; ++i) {
        s.vx[i] = vertices[3 * i];
        s.vy[i] = vertices[3 * i + 1];
        s.vz[i] = vertices[3 * i + 2];
        v.push_back({s.vx[i], s.vy[i], s.vz[i]});
        reach = std::max(reach, length(v.back()));
    }
    s.num_vertices = static_cast<uint8_t>(count);
    s.radius = radius;
    s.bound = static_cast<float>(reach) + radius;
    CUDA_CHECK_ARG(std::isfinite(s.bound) && s.bound > 0);
    if (count > 2) {
        find_faces(s, v);
        CUDA_CHECK_ARG(s.num_faces > 0 && "vertices must not lie on a line");
    }
    find_edges(s, v);

    CUDA_CHECK(cudaMemcpy(arena->shapes + index, &s, sizeof(s), cudaMemcpyHostToDevice));
    arena->max_bound = std::max(arena->max_bound, s.bound);
    return cudaSuccess;
}
