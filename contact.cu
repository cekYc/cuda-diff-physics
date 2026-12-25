#include "contact.cuh"

#include "vec3.cuh"

#include <cfloat>

constexpr uint32_t kBlock = 128;

// Aşağıdaki uzunluklar çiftin büyüklüğüyle (iki sınır yarıçapının toplamı) çarpılır.
constexpr float kConverged = 2e-6f;       // uzaklıkta ve derinlikte aranan doğruluk
constexpr float kThin = 1e-6f;            // float32 yuvarlamasıyla düzlemden ayırt edilemeyen yükseklik
constexpr float kTouching = 1e-5f;        // çekirdekler bundan yakınsa kesişiyor sayılır
constexpr float kNearlyTouching = 1e-3f;  // çekirdekler bundan yakınsa GJK'nın yönü yuvarlamaya duyarlıdır
constexpr float kClearance = 1e-2f;       // en derin noktaları bulmak için bırakılan aralık

constexpr float kFaceCosine = 0.9999f;  // normal bir yüzün normaline bu kadar (0,8 derece) yakınsa temas yüzdedir

// Kenar çiftlerini tek tek denemenin (kenar x kenar x köşe) EPA'dan ucuz olduğu iş miktarı, ölçümle seçildi.
constexpr uint32_t kMaxEdgeWork = 8192;

constexpr uint32_t kMaxGjkSteps = 32;
constexpr uint32_t kMaxEpaSteps = 48;
constexpr uint32_t kHullVertices = 40;
constexpr uint32_t kHullFaces = 2 * kHullVertices - 4;

// ---- Minkowski farkı ----------------------------------------------------------------------------
//
// GJK ve EPA, iki çekirdeğin (yarıçapsız zarfın) farkı A - B = {a - b} üzerinde çalışır: fark orijine ne
// kadar uzaksa çekirdekler o kadar ayrıktır, orijini içeriyorsa kesişirler. Hesap A'nın merkezinde ve
// eksenlerinde yapılır; cisimlerin dünyanın neresinde olduğu doğruluğu etkilemez.

struct Vertex {
    float3 w;      // a - b
    uint8_t a, b;  // iki şekildeki köşe numaraları
};

static __device__ float3 vertex(const Shape& s, uint32_t i) { return make_float3(s.vx[i], s.vy[i], s.vz[i]); }

// d yönünde en uçtaki köşe.
static __device__ uint8_t farthest(const Shape& s, float3 d) {
    uint32_t best = 0;
    float best_height = -FLT_MAX;
    for (uint32_t i = 0; i < s.num_vertices; ++i) {
        const float height = dot(d, vertex(s, i));
        if (height > best_height) {
            best_height = height;
            best = i;
        }
    }
    return static_cast<uint8_t>(best);
}

struct Pair {
    const Shape* a;
    const Shape* b;
    float4 q;    // B'nin A'nın eksenlerine göre dönüşü
    float3 t;    // B'nin merkezinin A'nın eksenlerindeki yeri
    float size;  // toleransların ölçeği

    __device__ float3 point_a(uint32_t i) const { return vertex(*a, i); }
    __device__ float3 point_b(uint32_t i) const { return rotate(q, vertex(*b, i)) + t; }

    __device__ Vertex support(float3 d) const {
        Vertex p;
        p.a = farthest(*a, d);
        p.b = farthest(*b, rotate(conjugate(q), -d));
        p.w = point_a(p.a) - point_b(p.b);
        return p;
    }
};

static __device__ float3 load3(const float* p, uint32_t stride, uint32_t i) {
    return make_float3(p[i], p[stride + i], p[2 * stride + i]);
}
static __device__ float4 load4(const float* p, uint32_t stride, uint32_t i) {
    return make_float4(p[i], p[stride + i], p[2 * stride + i], p[3 * stride + i]);
}
static __device__ void store3(float* p, uint32_t stride, uint32_t i, float3 v) {
    p[i] = v.x;
    p[stride + i] = v.y;
    p[2 * stride + i] = v.z;
}

static __device__ Pair load_pair(const Arena& a, uint32_t p) {
    const uint32_t i = a.pair_a[p], j = a.pair_b[p];
    const float4 to_a = conjugate(load4(a.q, a.stride, i));
    Pair m;
    m.a = a.shapes + a.shape[i];
    m.b = a.shapes + a.shape[j];
    m.q = multiply(to_a, load4(a.q, a.stride, j));
    m.t = rotate(to_a, load3(a.x, a.stride, j) - load3(a.x, a.stride, i));
    m.size = m.a->bound + m.b->bound;
    return m;
}

// ---- Simplex'in orijine en yakın noktası --------------------------------------------------------

struct Nearest {
    float3 v;  // = toplam u[k] * p[index[k]].w
    float distance2 = FLT_MAX;
    uint32_t n = 0;
    uint32_t index[3];
    float u[3];

    __device__ void add(uint32_t i, float weight) {
        index[n] = i;
        u[n++] = weight;
    }
};

// Aşağıdakiler, buldukları nokta best'ten yakınsa onu değiştirir.
static __device__ void try_segment(const Vertex* p, uint32_t i, uint32_t j, Nearest& best) {
    const float3 a = p[i].w, e = p[j].w - a;
    const float along = -dot(a, e), length2 = dot(e, e);
    const float s = along <= 0 ? 0.0f : along >= length2 ? 1.0f : along / length2;
    float3 v = s < 1 ? a + s * e : p[j].w;
    // Nokta orijine çok yakınsa yuvarlama v'yi doğruya dik olmaktan çıkarır; dik bileşeni yeniden al.
    if (s > 0 && s < 1) v = v - (dot(v, e) / length2) * e;
    if (!(dot(v, v) < best.distance2)) return;
    best.v = v;
    best.distance2 = dot(v, v);
    best.n = 0;
    if (s < 1) best.add(i, 1 - s);
    if (s > 0) best.add(j, s);
}

static __device__ void try_triangle(const Vertex* p, uint32_t i, uint32_t j, uint32_t k, Nearest& best) {
    const float3 a = p[i].w, b = p[j].w, c = p[k].w;
    const float3 n = cross(b - a, c - a);
    const float u = dot(n, cross(b, c)), v = dot(n, cross(c, a)), w = dot(n, cross(a, b));
    if (u > 0 && v > 0 && w > 0) {  // orijinin izdüşümü üçgenin içinde
        const float3 nearest = (dot(n, a) / dot(n, n)) * n;
        if (!(dot(nearest, nearest) < best.distance2)) return;
        const float scale = 1 / (u + v + w);
        best.v = nearest;
        best.distance2 = dot(nearest, nearest);
        best.n = 0;
        best.add(i, scale * u);
        best.add(j, scale * v);
        best.add(k, scale * w);
        return;
    }
    try_segment(p, i, j, best);
    try_segment(p, i, k, best);
    try_segment(p, j, k, best);
}

// Orijin, (i, j, k) yüzünün l köşesinden öteki yanındaysa yüzü dener ve true döndürür. Dörtyüzlü neredeyse
// yassıysa hangi yanın iç olduğu bilinemez; o zaman da yüz denenir.
static __device__ bool try_outside(const Vertex* p, uint32_t i, uint32_t j, uint32_t k, uint32_t l, float thin,
                                   Nearest& best) {
    const float3 a = p[i].w, n = cross(p[j].w - a, p[k].w - a);
    const float inside = dot(n, p[l].w - a), origin = -dot(n, a);
    if (inside * inside > thin * thin * dot(n, n) && inside * origin > 0) return false;
    try_triangle(p, i, j, k, best);
    return true;
}

// ---- GJK ----------------------------------------------------------------------------------------

struct Simplex {
    Vertex p[4];
    float u[4];  // en yakın noktanın ağırlıkları
    uint32_t n;
};

static __device__ bool contains(const Vertex* p, uint32_t n, const Vertex& v) {
    for (uint32_t i = 0; i < n; ++i)
        if (p[i].a == v.a && p[i].b == v.b) return true;
    return false;
}

// Denenen yönlerin en iyisi: B'yi normal boyunca depth kadar kaydırmak çekirdekleri ayırır. Çekirdekler zaten
// ayrıksa depth eksi, aralarındaki uzaklık -depth'tir. Her yön geçerli bir ayırma verdiği için en küçüğünü
// saklamak yeter; arama yuvarlama yüzünden erken bitse bile sonuç tutarlı kalır.
struct Separation {
    float depth = FLT_MAX;
    float3 normal;      // A'dan B'ye
    float3 on_a, on_b;  // çekirdeklerin en yakın (ya da en derin) noktaları
};

// Farkın p'lerle verilen noktasının iki çekirdekteki karşılıkları.
static __device__ void set_witness(const Pair& m, const Vertex* p, const float* u, uint32_t n, Separation& s) {
    s.on_a = s.on_b = make_float3(0, 0, 0);
    for (uint32_t k = 0; k < n; ++k) {
        s.on_a = s.on_a + u[k] * m.point_a(p[k].a);
        s.on_b = s.on_b + u[k] * m.point_b(p[k].b);
    }
}

enum class Cores { kFar, kApart, kOverlap };

// Farkın orijine en yakın noktasını (v) arar. Çekirdekler reach'ten uzaksa temas olamaz, hesap yarıda
// kesilir (kFar). Yalnızca kApart'ta best dolar. kOverlap'te simplex orijini içerir ya da ona değer; EPA
// oradan devam eder.
static __device__ Cores gjk(const Pair& m, float reach, Simplex& s, Separation& best) {
    const float touching = kTouching * m.size;
    Separation found;
    s.n = 0;
    float3 v = -m.t;  // yalnızca ilk arama yönü
    if (length(v) < touching) v = make_float3(1, 0, 0);

    for (uint32_t step = 0; step < kMaxGjkSteps; ++step) {
        const Vertex p = m.support(-v);
        const float distance = length(v);
        const float bound = dot(v, p.w) / distance;  // farkın tamamı v yönünde en az bu kadar uzaktadır
        if (bound > reach) return Cores::kFar;
        if (s.n > 0) {
            if (-bound < found.depth) {
                found.depth = -bound;
                found.normal = (-1 / distance) * v;
            }
            // Uzaklık ile alt sınır arasındaki boşluğa bakılır. Uzaklığın azalıp azalmadığına bakmak yetmez:
            // neredeyse paralel yüzlerde yön hâlâ yanlışken uzaklık son basamağa kadar aynı kalır.
            if (distance - bound <= kConverged * m.size || contains(s.p, s.n, p)) break;
        }

        s.p[s.n] = p;
        Nearest nearest;
        if (s.n == 0) {
            nearest.v = p.w;
            nearest.add(0, 1.0f);
        } else if (s.n == 1) {
            try_segment(s.p, 0, 1, nearest);
        } else if (s.n == 2) {
            try_triangle(s.p, 0, 1, 2, nearest);
        } else {
            const float thin = kThin * m.size;
            bool outside = try_outside(s.p, 0, 1, 2, 3, thin, nearest);
            outside |= try_outside(s.p, 0, 1, 3, 2, thin, nearest);
            outside |= try_outside(s.p, 0, 2, 3, 1, thin, nearest);
            outside |= try_outside(s.p, 1, 2, 3, 0, thin, nearest);
            if (!outside) {
                s.n = 4;
                return Cores::kOverlap;
            }
        }
        for (uint32_t k = 0; k < nearest.n; ++k) {
            s.p[k] = s.p[nearest.index[k]];  // index artan sırada, üzerine yazılan artık gerekmiyor
            s.u[k] = nearest.u[k];
        }
        s.n = nearest.n;
        v = nearest.v;
        if (length(v) <= touching) return Cores::kOverlap;
    }
    set_witness(m, s.p, s.u, s.n, found);
    best = found;
    return Cores::kApart;
}

// ---- Bilinen yönler -----------------------------------------------------------------------------
//
// Farkın her yüzü ya A'nın ya B'nin bir yüzüne paraleldir ya da bir kenar çiftinin gerdiği paralelkenardır.
// Kesişen çekirdekleri ayıran en iyi yön bunlardan biridir; az kenarlı şekillerde hepsini denemek yeter.

static __device__ void try_faces(const Pair& m, Separation& best) {
    for (uint32_t f = 0; f < m.a->num_faces; ++f) {
        const float3 n = make_float3(m.a->nx[f], m.a->ny[f], m.a->nz[f]);
        const float3 b = m.point_b(farthest(*m.b, rotate(conjugate(m.q), -n)));
        const float depth = dot(n, m.point_a(m.a->face_vertices[m.a->face_start[f]]) - b);
        if (depth < best.depth) {
            best.depth = depth;
            best.normal = n;
        }
    }
    for (uint32_t f = 0; f < m.b->num_faces; ++f) {
        const float3 n = -rotate(m.q, make_float3(m.b->nx[f], m.b->ny[f], m.b->nz[f]));
        const float3 a = m.point_a(farthest(*m.a, n));
        const float depth = dot(n, a - m.point_b(m.b->face_vertices[m.b->face_start[f]]));
        if (depth < best.depth) {
            best.depth = depth;
            best.normal = n;
        }
    }
}

// Köşelerin d yönündeki en küçük (x) ve en büyük (y) yüksekliği.
static __device__ float2 extent(const Shape& s, float3 d) {
    float2 e = make_float2(FLT_MAX, -FLT_MAX);
    for (uint32_t i = 0; i < s.num_vertices; ++i) {
        const float height = dot(d, vertex(s, i));
        e.x = fminf(e.x, height);
        e.y = fmaxf(e.y, height);
    }
    return e;
}

static __device__ void try_edges(const Pair& m, Separation& best) {
    for (uint32_t j = 0; j < m.b->num_edges; ++j) {
        const float3 b = rotate(m.q, vertex(*m.b, m.b->edges[j][1]) - vertex(*m.b, m.b->edges[j][0]));
        for (uint32_t i = 0; i < m.a->num_edges; ++i) {
            const float3 a = vertex(*m.a, m.a->edges[i][1]) - vertex(*m.a, m.a->edges[i][0]);
            float3 n = cross(a, b);
            const float length2 = dot(n, n);
            if (length2 <= 1e-12f * dot(a, a) * dot(b, b)) continue;  // paralel kenarlar yüz germez
            n = (1 / sqrtf(length2)) * n;
            const float2 on_a = extent(*m.a, n), on_b = extent(*m.b, rotate(conjugate(m.q), n));
            const float shift = dot(n, m.t);
            const float forward = on_a.y - (on_b.x + shift), backward = on_b.y + shift - on_a.x;
            if (fminf(forward, backward) < best.depth) {
                best.depth = fminf(forward, backward);
                best.normal = forward < backward ? n : -n;
            }
        }
    }
}

// Bulunan yöndeki en derin noktalar. B o yönde depth'ten biraz fazla kaydırılınca çekirdekler kesinlikle
// ayrılır; o durumdaki en yakın noktalar, geri kaydırılınca en derin noktalardır.
static __device__ void set_deepest_points(Pair m, Separation& best) {
    const float3 shift = (best.depth + kClearance * m.size) * best.normal;
    m.t = m.t + shift;
    Simplex s;
    Separation apart;
    gjk(m, FLT_MAX, s, apart);
    best.on_a = apart.on_a;
    best.on_b = apart.on_b - shift;
}

// ---- EPA ----------------------------------------------------------------------------------------
//
// Kenarı çok olan şekillerde kullanılır. Farkın içinde orijini saran bir çokyüzlüyü, orijine en yakın yüzünden
// dışarı doğru büyütür. Farkın kendi yüzüne varılınca o yüzün normali en kısa ayırma yönü, uzaklığı da girişme
// derinliğidir.

// ±directions yönlerinde simplex'ten en uzağa giden köşeyi ekler. Hepsinde fark yassıysa false.
static __device__ bool add_farthest(const Pair& m, Simplex& s, const float3* directions, uint32_t count) {
    float best = kTouching * m.size;
    bool found = false;
    for (uint32_t i = 0; i < 2 * count; ++i) {
        const float3 d = i < count ? directions[i] : -directions[i - count];
        const Vertex p = m.support(d);
        const float distance = dot(d, p.w - s.p[0].w);
        if (distance > best) {
            best = distance;
            s.p[s.n] = p;
            found = true;
        }
    }
    s.n += found;
    return found;
}

// Simplex'i dörtyüzlüye tamamlar. Fark yassıysa (iki küre, kesişen iki kapsül, aynı düzlemde iki levha)
// false döndürür; normal, farkın kalınlığının olmadığı yöndür.
static __device__ bool grow(const Pair& m, Simplex& s, float3& normal) {
    const float thin = kThin * m.size;
    float3 d[3] = {make_float3(1, 0, 0), make_float3(0, 1, 0), make_float3(0, 0, 1)};
    float3 n = make_float3(0, 0, 0);
    if (s.n == 3) {
        n = cross(s.p[1].w - s.p[0].w, s.p[2].w - s.p[0].w);
        if (length(n) <= thin * m.size) s.n = 2;  // çizgiye inmiş üçgen
    }
    if (s.n == 2 && length(s.p[1].w - s.p[0].w) <= thin) s.n = 1;

    normal = d[0];
    if (s.n == 1 && !add_farthest(m, s, d, 3)) return false;
    if (s.n == 2) {
        const float3 e = s.p[1].w - s.p[0].w;
        const float3 side = cross(e, fabsf(e.x) < 0.5f * length(e) ? d[0] : d[1]);
        d[0] = (1 / length(side)) * side;
        d[1] = (1 / length(e)) * cross(e, d[0]);
        normal = d[0];
        if (!add_farthest(m, s, d, 2)) return false;
        n = cross(s.p[1].w - s.p[0].w, s.p[2].w - s.p[0].w);
    }
    if (s.n == 3) {
        normal = d[0] = (1 / length(n)) * n;
        return add_farthest(m, s, d, 1);
    }
    return true;
}

struct Hull {
    enum State : uint8_t { kOpen, kDone, kRemoved, kFree };  // kDone: yüz çokyüzlüde ama artık seçilmez

    Vertex p[kHullVertices];
    float3 normal[kHullFaces];      // dış birim normal
    float distance[kHullFaces];     // yüz düzleminin orijine işaretli uzaklığı
    uint8_t corner[kHullFaces][3];  // dışarıdan bakınca saat yönünün tersine
    uint8_t across[kHullFaces][3];  // corner[c] - corner[c + 1] kenarının öteki yanındaki yüz
    State state[kHullFaces];
    uint32_t vertices, faces;  // faces: kullanılan yerler, aralarında kFree olabilir

    __device__ void set_face(uint32_t f, uint8_t i, uint8_t j, uint8_t k, float size) {
        const float3 e1 = p[j].w - p[i].w, e2 = p[k].w - p[i].w, e3 = p[k].w - p[j].w;
        const float3 n = cross(e1, e2);
        const float area = length(n), longest = sqrtf(fmaxf(dot(e1, e1), fmaxf(dot(e2, e2), dot(e3, e3))));
        corner[f][0] = i;
        corner[f][1] = j;
        corner[f][2] = k;
        if (area > kTouching * size * longest) {
            normal[f] = (1 / area) * n;
            distance[f] = dot(normal[f], p[i].w);
            state[f] = kOpen;
        } else {  // çizgiye inmiş üçgenin normali güvenilmez: hiç seçilmez, komşusu görünüyorsa o da görünür
            normal[f] = make_float3(0, 0, 0);
            distance[f] = -FLT_MAX;
            state[f] = kDone;
        }
    }

    // v'yi ekler: seed'den başlayıp komşudan komşuya geçerek v'den görünen yüzleri kaldırır, açılan boşluğun
    // kenarlarını v'ye bağlar. Yer yoksa ya da yuvarlama yüzünden boşluğun kenarı tek bir kapalı halka
    // değilse çokyüzlüye dokunmadan false döndürür.
    __device__ bool add_vertex(uint32_t seed, const Vertex& v, float size) {
        if (vertices == kHullVertices) return false;
        struct Edge {
            uint8_t face, corner;  // kenar, kalan yüzün gözünden
        };
        Edge stack[2 * kHullFaces], rim[kHullVertices];
        uint8_t removed[kHullFaces];
        State before[kHullFaces];
        uint32_t depth = 0, edges = 0, count = 0;

        // Kenarın karşı yüzdeki numarası: karşı yüz aynı kenarı ters yönde gezer.
        auto push = [&](uint32_t f, uint32_t c) {
            const uint8_t g = across[f][c], to = corner[f][(c + 1) % 3];
            const uint8_t d = corner[g][0] == to ? 0 : corner[g][1] == to ? 1 : 2;
            stack[depth++] = {g, d};
        };
        auto remove = [&](uint32_t f) {
            before[count] = state[f];
            removed[count++] = static_cast<uint8_t>(f);
            state[f] = kRemoved;
        };

        remove(seed);
        for (uint32_t c = 3; c-- > 0;) push(seed, c);
        bool closed = true;
        while (depth > 0) {
            const Edge e = stack[--depth];
            if (state[e.face] == kRemoved) continue;
            if (dot(normal[e.face], v.w) - distance[e.face] > kThin * size) {
                remove(e.face);
                push(e.face, (e.corner + 2) % 3);
                push(e.face, (e.corner + 1) % 3);
            } else {
                if (edges == kHullVertices) {
                    closed = false;
                    break;
                }
                rim[edges++] = e;
            }
        }
        // Bu gezinti kenarları sırayla verir: her biri bir öncekinin bittiği köşede başlamalı.
        closed = closed && edges >= 3;
        for (uint32_t k = 0; closed && k < edges; ++k) {
            const Edge e = rim[k], next = rim[(k + 1) % edges];
            closed = corner[e.face][e.corner] == corner[next.face][(next.corner + 1) % 3];
        }
        uint32_t room = kHullFaces - faces + count;
        for (uint32_t f = 0; f < faces; ++f) room += state[f] == kFree;
        if (!closed || edges > room) {
            for (uint32_t k = 0; k < count; ++k) state[removed[k]] = before[k];
            return false;
        }

        for (uint32_t k = 0; k < count; ++k) state[removed[k]] = kFree;
        const uint8_t w = static_cast<uint8_t>(vertices++);
        p[w] = v;
        uint8_t slot[kHullVertices];
        for (uint32_t k = 0, f = 0; k < edges; ++k, ++f) {
            while (f < faces && state[f] != kFree) ++f;
            if (f == faces) ++faces;
            slot[k] = static_cast<uint8_t>(f);
        }
        for (uint32_t k = 0; k < edges; ++k) {
            const Edge e = rim[k];
            const uint8_t f = slot[k];
            set_face(f, corner[e.face][(e.corner + 1) % 3], corner[e.face][e.corner], w, size);
            across[f][0] = e.face;
            across[f][1] = slot[(k + 1) % edges];
            across[f][2] = slot[(k + edges - 1) % edges];
            across[e.face][e.corner] = f;
        }
        return true;
    }
};

static __device__ void epa(const Pair& m, Simplex& s, Separation& best) {
    float3 flat;
    if (s.n < 4 && !grow(m, s, flat)) {
        if (dot(flat, m.t) < 0) flat = -flat;  // iki yön eşit, B'nin yanını seç
        const float depth = dot(flat, m.support(flat).w);
        if (depth < best.depth) {
            best.depth = depth;
            best.normal = flat;
        }
        return;
    }

    Hull h;
    h.vertices = h.faces = 4;
    for (uint32_t i = 0; i < 4; ++i) h.p[i] = s.p[i];
    const float3 o = h.p[0].w;
    if (dot(cross(h.p[1].w - o, h.p[2].w - o), h.p[3].w - o) > 0) {  // normaller dışarı baksın
        h.p[1] = s.p[2];
        h.p[2] = s.p[1];
    }
    const uint8_t corners[4][3] = {{0, 1, 2}, {0, 3, 1}, {0, 2, 3}, {1, 3, 2}};
    const uint8_t across[4][3] = {{1, 3, 2}, {2, 3, 0}, {0, 3, 1}, {1, 2, 0}};
    for (uint32_t f = 0; f < 4; ++f) {
        h.set_face(f, corners[f][0], corners[f][1], corners[f][2], m.size);
        for (uint32_t c = 0; c < 3; ++c) h.across[f][c] = across[f][c];
    }

    const float tolerance = kConverged * m.size;
    for (uint32_t step = 0; step < kMaxEpaSteps; ++step) {
        uint32_t f = h.faces;
        for (uint32_t g = 0; g < h.faces; ++g)
            if (h.state[g] == Hull::kOpen && (f == h.faces || h.distance[g] < h.distance[f])) f = g;
        if (f == h.faces || h.distance[f] >= best.depth - tolerance) break;  // kalanlar daha iyisini veremez

        const Vertex p = m.support(h.normal[f]);
        const float depth = dot(h.normal[f], p.w);
        if (depth < best.depth) {
            best.depth = depth;
            best.normal = h.normal[f];
        }
        // Yüz farkın sınırındaysa ya da çokyüzlü oradan büyütülemiyorsa sıradaki yüze geçilir.
        if (depth - h.distance[f] <= tolerance || contains(h.p, h.vertices, p) || !h.add_vertex(f, p, m.size))
            h.state[f] = Hull::kDone;
    }
}

// Her çift için normal, derinlik ve tek temas noktası.
static __global__ void find_contacts(Arena a) {
    const uint32_t p = blockIdx.x * kBlock + threadIdx.x;
    if (p >= a.num_pairs) return;
    a.contact_count[p] = 0;
    const Pair m = load_pair(a, p);
    const float reach = m.a->radius + m.b->radius;

    Simplex s;
    Separation best;
    const Cores cores = gjk(m, reach, s, best);
    if (cores == Cores::kFar) return;
    if (cores == Cores::kOverlap) {
        try_faces(m, best);
        const uint32_t edge_pairs = m.a->num_edges * m.b->num_edges;
        const bool few = edge_pairs * (m.a->num_vertices + m.b->num_vertices) <= kMaxEdgeWork;
        if (few) try_edges(m, best);
        // Kalan durumlar: köşesi bol şekiller ve hiç yönü olmayan yassı farklar (küreler, eksendeş kapsüller).
        if (!few || best.depth == FLT_MAX) epa(m, s, best);
        set_deepest_points(m, best);
    } else if (best.depth > -kNearlyTouching * m.size) {
        const float before = best.depth;
        try_faces(m, best);
        if (best.depth < before) set_deepest_points(m, best);
    }
    const float depth = reach + best.depth;
    if (!(depth > 0)) return;

    const float4 qa = load4(a.q, a.stride, a.pair_a[p]);
    const float3 middle = 0.5f * (best.on_a + best.on_b + (m.a->radius - m.b->radius) * best.normal);
    a.contact_count[p] = 1;
    store3(a.contact_normal, a.pair_stride, p, rotate(qa, best.normal));
    store3(a.contact_point, a.pair_stride, p, rotate(qa, middle));
    a.contact_depth[p] = depth;
}

// ---- Düz yüzeylerin teması ----------------------------------------------------------------------
//
// Normal bir yüze dikse o yüz referans alınır; karşı cismin yüzü (kapsülde doğru parçası) referans yüzün
// kenarlarından kırpılır ve referans düzlemin altında kalan köşelerden en geniş dördü seçilir.

struct FaceFit {
    uint32_t face;
    float cosine;
};

// Normali d'ye en yakın yüz. Yüzü olmayan şekilde cosine -1 kalır.
static __device__ FaceFit aligned_face(const Shape& s, float3 d) {
    FaceFit best = {0, -1.0f};
    for (uint32_t f = 0; f < s.num_faces; ++f) {
        const float cosine = dot(d, make_float3(s.nx[f], s.ny[f], s.nz[f]));
        if (cosine > best.cosine) best = {f, cosine};
    }
    return best;
}

// Çokgenin, from'dan geçen ve inward'a bakan yarı düzlemde kalan parçası (Sutherland-Hodgman). Bir ya da
// iki noktalı "çokgenlerde" de çalışır; iki noktada bazı köşeler yinelenir.
static __device__ uint32_t clip(const float3* in, uint32_t count, float3 inward, float3 from, float slack,
                                float3* out) {
    uint32_t n = 0;
    float3 last = in[count - 1];
    float last_height = dot(inward, last - from) + slack;
    for (uint32_t i = 0; i < count; ++i) {
        const float height = dot(inward, in[i] - from) + slack;
        if ((height >= 0) != (last_height >= 0))
            out[n++] = last + (last_height / (last_height - height)) * (in[i] - last);
        if (height >= 0) out[n++] = in[i];
        last = in[i];
        last_height = height;
    }
    return n;
}

static __global__ void build_manifolds(Arena a) {
    const uint32_t p = blockIdx.x * kBlock + threadIdx.x;
    if (p >= a.num_pairs || a.contact_count[p] == 0) return;
    const Pair m = load_pair(a, p);
    const float4 qa = load4(a.q, a.stride, a.pair_a[p]);
    const float3 normal = rotate(conjugate(qa), load3(a.contact_normal, a.pair_stride, p));  // A'nın eksenlerinde

    const float4 to_b = conjugate(m.q);
    const FaceFit fit_a = aligned_face(*m.a, normal), fit_b = aligned_face(*m.b, rotate(to_b, -normal));
    const bool flip = fit_b.cosine > fit_a.cosine + 1e-5f;  // eşitlikte hep A, seçim yuvarlamaya kalmasın
    const FaceFit fit = flip ? fit_b : fit_a, other_fit = flip ? fit_a : fit_b;
    if (fit.cosine < kFaceCosine) return;  // kenar kenara ya da köşede temas, tek nokta yeter

    // Buradan sonrası referans cismin eksenlerinde.
    const Shape& ref = flip ? *m.b : *m.a;
    const Shape& other = flip ? *m.a : *m.b;
    const float3 out = flip ? rotate(to_b, -normal) : normal;
    const float slack = kTouching * m.size;

    float3 buffer[2][2 * kMaxVertices];
    float3 *polygon = buffer[0], *clipped = buffer[1];
    uint32_t count = 0;
    const bool flat = other.num_faces > 0;
    const uint32_t begin = flat ? other.face_start[other_fit.face] : 0;
    const uint32_t end = flat ? other.face_start[other_fit.face + 1] : other.num_vertices;
    for (uint32_t k = begin; k < end; ++k) {
        const uint32_t i = flat ? other.face_vertices[k] : k;
        polygon[count++] = flip ? rotate(to_b, m.point_a(i) - m.t) : m.point_b(i);
    }

    const float3 face_normal = make_float3(ref.nx[fit.face], ref.ny[fit.face], ref.nz[fit.face]);
    const uint32_t ref_begin = ref.face_start[fit.face], ref_end = ref.face_start[fit.face + 1];
    float3 from = vertex(ref, ref.face_vertices[ref_end - 1]);
    for (uint32_t k = ref_begin; k < ref_end && count > 0; ++k) {
        const float3 to = vertex(ref, ref.face_vertices[k]);
        const float3 inward = cross(out, to - from);  // kırpma, derinlik gibi normal boyunca
        count = clip(polygon, count, (1 / length(inward)) * inward, from, slack, clipped);
        float3* const previous = polygon;
        polygon = clipped;
        clipped = previous;
        from = to;
    }

    // Her noktanın normal boyunca referans düzleme uzaklığı, kendi yerindeki derinliktir. Yalnızca girişen
    // noktalar kalır; find_contacts'ın bulduğu en derin nokta karşı yüzün köşesi değilse listeye o da girer.
    const float reach = ref.radius + other.radius;
    const float slope = 1 / dot(face_normal, out);
    float depth[2 * kMaxVertices];
    float deepest = 0;
    uint32_t kept = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const float below = slope * dot(face_normal, from - polygon[i]);
        if (!(below + reach > 0)) continue;
        polygon[kept] = polygon[i] + 0.5f * (below + ref.radius - other.radius) * out;
        depth[kept++] = below + reach;
        deepest = fmaxf(deepest, below + reach);
    }
    const float3 first = load3(a.contact_point, a.pair_stride, p);  // find_contacts'ın noktası, dünya eksenlerinde
    const float first_depth = a.contact_depth[p];
    if (kept == 0) {  // ya yüzler yalnızca değiyor ya da temas yüzün kenarında; ikincisinde o nokta kalır
        if (first_depth <= slack) a.contact_count[p] = 0;
        return;
    }

    float3 chosen[kMaxContacts];
    float chosen_depth[kMaxContacts];
    uint32_t chosen_count = 0;
    auto choose = [&](float3 point, float d) {
        chosen[chosen_count] = point;
        chosen_depth[chosen_count++] = d;
    };

    if (first_depth > deepest + slack) {
        const float3 in_a = rotate(conjugate(qa), first);
        choose(flip ? rotate(to_b, in_a - m.t) : in_a, first_depth);
    } else {
        uint32_t i = 0;  // eşit derinliktekilerin ilki
        while (depth[i] < deepest - slack) ++i;
        choose(polygon[i], depth[i]);
    }

    // İkinci nokta birinciye en uzak olan; üçüncü ve dördüncü, ikisinin iki yanında en geniş üçgeni yapanlar.
    uint32_t best = 0;
    float best_value = slack;
    for (uint32_t i = 0; i < kept; ++i) {
        const float distance = length(polygon[i] - chosen[0]);
        if (distance > best_value) {
            best_value = distance;
            best = i;
        }
    }
    if (best_value > slack) {
        choose(polygon[best], depth[best]);
        const float3 across = cross(face_normal, chosen[1] - chosen[0]);
        for (float side = 1; side >= -1; side -= 2) {
            best_value = slack * length(across);
            for (uint32_t i = 0; i < kept; ++i) {
                const float distance = side * dot(across, polygon[i] - chosen[0]);
                if (distance > best_value) {
                    best_value = distance;
                    best = i;
                }
            }
            if (best_value > slack * length(across)) choose(polygon[best], depth[best]);
        }
    }

    a.contact_count[p] = chosen_count;
    for (uint32_t k = 0; k < chosen_count; ++k) {
        const float3 in_a = flip ? rotate(m.q, chosen[k]) + m.t : chosen[k];
        store3(a.contact_point + 3 * k * a.pair_stride, a.pair_stride, p, rotate(qa, in_a));
        a.contact_depth[k * a.pair_stride + p] = chosen_depth[k];
    }
}

cudaError_t compute_contacts(const Arena* arena) {
    CUDA_CHECK_ARG(arena != nullptr && arena->base != nullptr);
    CUDA_CHECK_ARG(arena->num_pairs <= arena->max_pairs);
    if (arena->num_pairs == 0) return cudaSuccess;
    const uint32_t blocks = (arena->num_pairs + kBlock - 1) / kBlock;
    find_contacts<<<blocks, kBlock>>>(*arena);
    build_manifolds<<<blocks, kBlock>>>(*arena);
    CUDA_CHECK(cudaGetLastError());
    return cudaSuccess;
}
