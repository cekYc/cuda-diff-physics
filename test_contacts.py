"""Komşu çift aramasını ve GJK/EPA temaslarını, Python'daki bağımsız kaba kuvvet hesabıyla karşılaştırır.

    python test_contacts.py
"""

import math
import random
from array import array
from functools import lru_cache
from itertools import combinations

from engine import arena, box, capsule, expect_error, lib, read, set_shape, sphere, write

NO_ROTATION = (0, 0, 0, 1)
TETRAHEDRON = [(0.6, 0, -0.2), (-0.3, 0.5, -0.2), (-0.3, -0.5, -0.2), (0, 0, 0.6)], 0


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def along(a, s, d):
    return (a[0] + s * d[0], a[1] + s * d[1], a[2] + s * d[2])


def rotate(q, v):
    t = tuple(2 * c for c in cross(q, v))
    return along(along(v, q[3], t), 1, cross(q, t))


def turn(axis, degrees):
    half = math.radians(degrees) / 2
    return (*(math.sin(half) * c for c in axis), math.cos(half))


def as_float32(values):
    return tuple(array("f", values))


# ---- Komşu çiftler ----


def place(a, positions, shape_of=None):
    for c in range(3):
        write(a, a.x + 4 * c * a.stride, array("f", [p[c] for p in positions]))
    if shape_of:
        write(a, a.shape, array("I", shape_of))


def broad_phase(a, origin, cell_size):
    lib.compute_spatial_hash(a, *origin, cell_size)
    lib.sort_morton_keys(a)
    lib.find_pairs(a)
    return list(zip(read(a, a.pair_a, a.num_pairs), read(a, a.pair_b, a.num_pairs)))


def test_pairs_against_brute_force():
    rng = random.Random(1)
    radii = [0.5, 0.3, 0.1]
    n = 1500
    # Izgara x ekseninde 0'dan başlar; cisimlerin bir bölümü onun dışında kalır.
    positions = [as_float32([rng.uniform(-4, 12), rng.uniform(0, 8), rng.uniform(0, 8)]) for _ in range(n)]
    shape_of = [rng.randrange(3) for _ in range(n)]
    expected = []
    for i, j in combinations(range(n), 2):
        d = sub(positions[i], positions[j])
        if dot(d, d) < (radii[shape_of[i]] + radii[shape_of[j]]) ** 2:
            expected.append((i, j))

    with arena(n, num_shapes=3, max_pairs=len(expected)) as a:
        for s, radius in enumerate(radii):
            set_shape(a, s, *sphere(radius))
        place(a, positions, shape_of)
        pairs = broad_phase(a, (0, 0, 0), 1.01)
        assert sorted(pairs) == expected, "çiftler kaba kuvvetle aynı değil"
        assert broad_phase(a, (0, 0, 0), 1.01) == pairs, "çiftlerin sırası tekrarlanmıyor"
    print(f"{n} cisim: {len(expected)} komşu çift doğru")


def test_pairs_in_a_large_lattice():
    # 65536'dan çok cisimde find_pairs'in blok toplamları tek turda bitmez. Çapı 1 olan küreler 0,98 aralıkla:
    # her küre yalnızca eksen komşularına değer.
    n = 45
    positions = [(0.98 * x, 0.98 * y, 0.98 * z) for z in range(n) for y in range(n) for x in range(n)]
    expected = [
        (i, i + step)
        for i in range(n**3)
        for step, inside in ((1, i % n < n - 1), (n, i // n % n < n - 1), (n * n, i // n**2 < n - 1))
        if inside
    ]
    with arena(n**3, max_pairs=len(expected)) as a:
        set_shape(a, 0, *sphere(0.5))
        place(a, positions)
        assert sorted(broad_phase(a, (0, 0, 0), 1.01)) == expected
        lib.compute_contacts(a)
        assert set(read(a, a.contact_count, a.num_pairs)) == {1}
        assert all(abs(d - 0.02) < 1e-5 for d in read(a, a.contact_depth, a.num_pairs, "f"))
    print(f"{n**3} cisim: {len(expected)} komşu çift ve temas doğru")


# ---- GJK ve EPA ----


def solve(pairs):
    """Her elemanı iki (şekil, konum, yönelim) olan çiftlerin temasları: [(normal, [(nokta, derinlik)])]."""
    bodies = [body for pair in pairs for body in pair]
    n = len(bodies)
    with arena(n, num_shapes=n, max_pairs=len(pairs)) as a:
        for i, (shape, _, _) in enumerate(bodies):
            set_shape(a, i, *shape)
        place(a, [x for _, x, _ in bodies], range(n))
        for c in range(4):
            write(a, a.q + 4 * c * a.stride, array("f", [q[c] for _, _, q in bodies]))
        write(a, a.pair_a, array("I", range(0, n, 2)))
        write(a, a.pair_b, array("I", range(1, n, 2)))
        a.num_pairs = len(pairs)
        lib.compute_contacts(a)

        step = a.pair_stride
        count = read(a, a.contact_count, len(pairs))
        normal = read(a, a.contact_normal, 3 * step, "f")
        point = read(a, a.contact_point, 12 * step, "f")
        depth = read(a, a.contact_depth, 4 * step, "f")
    return [
        (
            tuple(normal[c * step + p] for c in range(3)),
            [(tuple(point[(3 * k + c) * step + p] for c in range(3)), depth[k * step + p]) for k in range(count[p])],
        )
        for p in range(len(pairs))
    ]


def test_known_contacts():
    cube = box(0.5, 0.5, 0.5)
    slab = box(2, 2, 0.5)
    o = 0.5 * (math.sqrt(2) - 1)  # 45 derece dönük iki karenin kesişimi olan sekizgenin yarım kenarı
    octagon = [(x, y) for u in (-0.5, 0.5) for v in (-o, o) for x, y in ((u, v), (v, u))]
    upright, lying, tilted = NO_ROTATION, turn((1, 0, 0), 90), turn((1, 0, 0), 1)

    def corners(height):
        """1 derece eğik küpün, üst yüzü z = 0,5'te olan levhaya batan alt köşeleri: (nokta, derinlik)."""
        found = []
        for x in (-0.5, 0.5):
            for y in (-0.5, 0.5):
                corner = along((0, 0, height), 1, rotate(tilted, (x, y, -0.5)))
                if corner[2] < 0.5:  # temas noktası, köşe ile yüzeyin ortasındadır
                    found.append(((corner[0], corner[1], (corner[2] + 0.5) / 2), 0.5 - corner[2]))
        return found

    cases = [  # A, B, B'nin konumu ve yönelimi -> normal, [(nokta, derinlik)]
        ("ayrık küreler", sphere(0.5), sphere(0.5), (1.1, 0, 0), upright, None, []),
        ("küre-küre", sphere(0.5), sphere(0.5), (0.9, 0, 0), upright, (1, 0, 0), [((0.45, 0, 0), 0.1)]),
        ("kutuda küre", cube, sphere(0.25), (0.2, 0.1, 0.74), upright, (0, 0, 1), [((0.2, 0.1, 0.495), 0.01)]),
        ("kaymış küpler", cube, cube, (0.3, 0.2, 0.99), upright, (0, 0, 1),
         [((x, y, 0.495), 0.01) for x in (-0.2, 0.5) for y in (-0.3, 0.5)]),
        ("çapraz kirişler", box(2, 0.25, 0.25), box(2, 0.25, 0.25), (0, 0, 0.49), turn((0, 0, 1), 90), (0, 0, 1),
         [((x, y, 0.245), 0.01) for x in (-0.25, 0.25) for y in (-0.25, 0.25)]),
        ("yatık kapsül", slab, capsule(0.5, 0.2), (0, 0, 0.69), lying, (0, 0, 1),
         [((0, y, 0.495), 0.01) for y in (-0.5, 0.5)]),
        ("eğik küp, iki köşesi batık", slab, cube, (0, 0, 1), tilted, (0, 0, 1), corners(1)),
        ("eğik küp, dört köşesi batık", slab, cube, (0, 0, 0.98), tilted, (0, 0, 1), corners(0.98)),
        ("yalnızca değen küpler", cube, cube, (0.3, 0, 1), upright, None, []),
    ]
    assert [len(points) for *_, points in cases] == [0, 1, 1, 4, 4, 2, 2, 4, 0]
    far = (300, -200, 100)  # sonuç, çiftin dünyadaki yerine bağlı olmamalı
    place_pair = lambda a, b, x, q: ((a, far, NO_ROTATION), (b, along(far, 1, x), q))
    for (name, *_, normal, points), (n, found) in zip(cases, solve([place_pair(*case[1:5]) for case in cases])):
        assert len(found) == len(points), (name, found)
        assert not normal or dot(n, normal) > 1 - 1e-6, (name, n)
        for point, depth in points:
            assert any(math.dist(point, p) < 1e-4 and abs(d - depth) < 1e-4 for p, d in found), (name, point, found)

    # Merkezleri çakışan cisimlerde birden çok yön eşit derecede iyidir, ama derinlik bellidir.
    concentric = [  # A, B, B'nin yönelimi -> derinlik
        (cube, cube, upright, 1),
        (sphere(0.5), sphere(0.25), upright, 0.75),
        (capsule(1, 0.1), capsule(0.5, 0.2), upright, 0.3),  # eksenleri aynı doğruda
        (capsule(1, 0.1), capsule(1, 0.1), lying, 0.2),  # eksenleri kesişiyor
    ]
    contacts = solve([place_pair(a, b, (0, 0, 0), q) for a, b, q, _ in concentric])
    for (*_, depth), (normal, found) in zip(concentric, contacts):
        assert abs(max(d for _, d in found) - depth) < 1e-4 and abs(dot(normal, normal) - 1) < 1e-5, (normal, found)

    # Sekizgenden dört köşe seçilir; hepsi gerçekten köşe olmalı ve ağırlık merkezini çevrelemeli.
    ((_, found),) = solve([place_pair(cube, cube, (0, 0, 0.99), turn((0, 0, 1), 45))])
    assert len(found) == 4 and all(abs(d - 0.01) < 1e-4 for _, d in found), found
    assert all(any(math.dist(p[:2], v) < 1e-4 for v in octagon) for p, _ in found), found
    assert {(x > 0, y > 0) for (x, y, _), _ in found} == {(s, t) for s in (False, True) for t in (False, True)}
    print(f"{len(cases) + len(concentric) + 1} bilinen temas doğru")


@lru_cache(maxsize=None)
def hull(vertices):
    """Köşelerin zarfının yüz normalleri ve kenarları (köşe numarası çiftleri).

    Motordan bağımsızdır: yüzler, bir yanında hiç köşe bulunmayan düzlemlerdeki köşe kümeleridir; kenar iki
    yüzün ortak iki köşesidir."""
    faces, normals = [], []
    for i, j, k in combinations(range(len(vertices)), 3):
        n = cross(sub(vertices[j], vertices[i]), sub(vertices[k], vertices[i]))
        length = math.sqrt(dot(n, n))
        if length < 1e-9:
            continue
        heights = [dot(n, sub(v, vertices[i])) / length for v in vertices]
        face = {m for m, height in enumerate(heights) if abs(height) < 1e-5}
        if (max(heights) < 1e-5 or min(heights) > -1e-5) and face not in faces:
            faces.append(face)
            normals.append(n)
    edges = combinations(range(len(vertices)), 2)
    return normals, [e for e in edges if len(faces) < 2 or sum(face.issuperset(e) for face in faces) > 1]


class Core:
    """Bir cismin çekirdeği: köşeleri, yüz normalleri ve kenarları, ilk cismin merkezine göre dünya eksenlerinde."""

    def __init__(self, vertices, position, q):
        normals, self.edges = hull(vertices)
        self.vertices = [along(rotate(q, v), 1, position) for v in vertices]
        self.normals = [rotate(q, n) for n in normals]

    def edge_vectors(self):
        return [sub(self.vertices[j], self.vertices[i]) for i, j in self.edges]


def core_depth(a, b):
    """Çekirdekleri ayıran en kısa kaydırma; ayrıklarsa aralarındaki uzaklığın eksilisi.

    En iyi yön farkın bir yüzüne, kenarına ya da köşesine diktir. Buna aday bütün yönler denenir."""
    directions = a.normals + b.normals + [sub(q, p) for p in a.vertices for q in b.vertices]
    directions += [cross(e, f) for e in a.edge_vectors() for f in b.edge_vectors()]
    for v, w in ((a, b), (b, a)):
        for (i, _), e in zip(v.edges, v.edge_vectors()):
            for r in w.vertices:
                r = sub(r, v.vertices[i])
                directions.append(along(r, -dot(r, e) / dot(e, e), e))
    best = math.inf
    for d in directions:
        length = math.sqrt(dot(d, d))
        if length > 1e-9:
            on_a, on_b = [dot(d, p) for p in a.vertices], [dot(d, p) for p in b.vertices]
            best = min(best, (max(on_a) - min(on_b)) / length, (max(on_b) - min(on_a)) / length)
    return best


def outside(p, core):
    """p'nin çekirdeğin dışına taşması (içerideyse sıfır ya da eksi)."""
    if not core.normals:  # küre ya da kapsül
        start, e = core.vertices[0], sub(core.vertices[-1], core.vertices[0])
        t = max(0, min(1, dot(sub(p, start), e) / (dot(e, e) or 1)))
        return math.dist(p, along(start, t, e))
    worst = -math.inf
    for n in core.normals:
        length, heights = math.sqrt(dot(n, n)), [dot(n, v) for v in core.vertices]
        worst = max(worst, (dot(n, p) - max(heights)) / length, (min(heights) - dot(n, p)) / length)
    return worst


def cylinder(sides, radius, half_height):
    angles = [2 * math.pi * k / sides for k in range(sides)]
    return [(radius * math.cos(t), radius * math.sin(t), z) for t in angles for z in (-half_height, half_height)], 0


def pebble(rng):
    """Elipsoit üzerinde 32 rastgele köşe: kenarı çok olduğu için EPA'ya düşen şekil."""
    points = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(32)]
    return [[c * r / math.hypot(*p) for c, r in zip(p, (0.6, 0.5, 0.4))] for p in points], 0


def various_shapes(rng):
    return [
        sphere(0.5), capsule(0.5, 0.2), box(0.5, 0.3, 0.7), box(0.6, 0.6, 0.02), (box(0.4, 0.3, 0.2)[0], 0.1),
        TETRAHEDRON, ([(0.5, 0.4, 0), (-0.5, 0.4, 0), (-0.5, -0.4, 0), (0.5, -0.4, 0)], 0.1),  # ve bir levha
        ([[rng.gauss(0, 0.4) for _ in range(3)] for _ in range(7)], 0),
    ]  # fmt: skip


def random_pairs(rng, shapes, count):
    """Rastgele yönelimli şekiller, değmelerine yakın uzaklıklarda."""
    for _ in range(count):
        chosen = [rng.choice(shapes) for _ in range(2)]
        rotations = []
        for _ in range(2):
            q = [rng.gauss(0, 1) for _ in range(4)]
            rotations.append([c / math.hypot(*q) for c in q])
        # B'yi rastgele bir yönde, tam değeceği uzaklığın %30'u ile %102'si arasına koy.
        d = [rng.gauss(0, 1) for _ in range(3)]
        d = [c / math.hypot(*d) for c in d]
        a, b = ([rotate(q, v) for v in vertices] for (vertices, _), q in zip(chosen, rotations))
        touching = max(dot(d, v) for v in a) - min(dot(d, v) for v in b) + chosen[0][1] + chosen[1][1]
        x = [rng.uniform(-50, 50) for _ in range(3)]
        yield tuple(zip(chosen, (x, along(x, touching * rng.uniform(0.3, 1.02), d)), rotations))


def aligned_pairs(rng, count):
    """Yüzleri, kenarları ya da köşeleri tam çakışan kutular: yuvarlamanın en çok karar değiştirdiği durumlar."""
    sizes, axes = (0.25, 0.5, 1), ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for _ in range(count):
        chosen = [box(*(rng.choice(sizes) for _ in range(3))) for _ in range(2)]
        rotations = [turn(rng.choice(axes), rng.choice((0, 45, 90, 180))) for _ in range(2)]
        yield tuple(zip(chosen, ((0, 0, 0), [rng.randrange(-8, 9) / 8 for _ in range(3)]), rotations))


def check_contacts(pairs, num_brute_force):
    pairs = [
        [((tuple(as_float32(v) for v in vertices), *as_float32([radius])), as_float32(x), as_float32(q))
         for (vertices, radius), x, q in pair]
        for pair in pairs
    ]  # fmt: skip
    num_touching = 0
    for index, (pair, (normal, found)) in enumerate(zip(pairs, solve(pairs))):
        ((shape_a, radius_a), x, qa), ((shape_b, radius_b), y, qb) = pair
        a, b = Core(shape_a, (0, 0, 0), qa), Core(shape_b, sub(y, x), qb)
        deepest = max((depth for _, depth in found), default=0)
        info = f"bulunan {normal} {found}\n{pair}"
        if index < num_brute_force:
            expected = core_depth(a, b) + radius_a + radius_b
            assert abs(max(expected, 0) - deepest) < 1e-4, f"beklenen derinlik {expected:.6f}, {info}"
        if not found:
            continue
        num_touching += 1
        # Normal birim olmalı ve B'yi o yönde deepest kadar kaydırmak gerçekten ayırmalı.
        assert abs(dot(normal, normal) - 1) < 1e-5, info
        needed = max(dot(normal, v) for v in a.vertices) - min(dot(normal, v) for v in b.vertices)
        needed += radius_a + radius_b
        assert abs(needed - deepest) < 1e-4, f"normal boyunca {needed:.6f}, {info}"
        if deepest < 0.05:
            # Sığ temasta nokta örtüşen bölgenin ortasındadır: iki cisimden de derinliğin yarısından çok taşamaz.
            for p, depth in found:
                assert outside(p, a) < radius_a + depth / 2 + 1e-4, info
                assert outside(p, b) < radius_b + depth / 2 + 1e-4, info
    return f"{len(pairs)} çift, {num_touching} temas; {num_brute_force} çiftte derinlik kaba kuvvetle aynı"


def test_random_contacts():
    # GJK'nın son yönü tam en iyi ayırma yönüne denk gelirse EPA onu geliştiremez; temas noktası o zaman da
    # bulunmalı. Bu, rastgele çiftlerde 80 binde bir göründüğü için ayrıca duruyor.
    beam = box(1, 0.25, 0.25), (-0.95, -0.55, -0.35), turn((1, 0, 0), 50)
    check_contacts([((TETRAHEDRON, (0, 0, 0), turn((1, 0, 0), 90)), beam)], 1)

    rng = random.Random(3)
    print("rastgele:", check_contacts(random_pairs(rng, various_shapes(rng), 3000), 300))
    print("hizalı:", check_contacts(aligned_pairs(rng, 3000), 150))
    rich = [pebble(rng), pebble(rng), cylinder(12, 0.5, 0.4), box(0.5, 0.3, 0.7)]
    print("çok köşeli:", check_contacts(random_pairs(rng, rich, 800), 20))


def test_errors():
    with arena(5000, num_shapes=2, max_pairs=10) as a:
        expect_error("index < arena->num_shapes", set_shape, a, 2, [(0, 0, 0)], 1)
        expect_error("count <= kMaxVertices", set_shape, a, 0, [(0, 0, 0)] * 33, 1)
        expect_error("radius >= 0", set_shape, a, 0, [(0, 0, 0)], -1)
        expect_error("s.bound > 0", set_shape, a, 0, [(0, 0, 0)], 0)
        expect_error("must not lie on a line", set_shape, a, 0, [(0, 0, 0), (1, 0, 0), (2, 0, 0)], 0)

        set_shape(a, 0, *sphere(0.5))
        expect_error("cell_size >= ", lib.compute_spatial_hash, a, 0, 0, 0, 1.0)
        expect_error("more than 4096 bodies share a grid cell", broad_phase, a, (0, 0, 0), 1.01)  # hepsi aynı yerde
        place(a, [(0.2 * i, 0, 0) for i in range(5000)])
        expect_error("max_pairs is 10", broad_phase, a, (0, 0, 0), 1.01)
        assert a.num_pairs == 0


if __name__ == "__main__":
    test_pairs_against_brute_force()
    test_pairs_in_a_large_lattice()
    test_known_contacts()
    test_random_contacts()
    test_errors()
    print("Komşu çiftler ve temaslar doğrulandı.")
