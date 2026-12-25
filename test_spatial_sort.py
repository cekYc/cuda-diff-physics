"""Uzamsal hash ile Morton sıralamasını, Python'daki bağımsız hesapla birebir karşılaştırır.

    python test_spatial_sort.py
"""

import math
import random
from array import array

from engine import Arena, arena, expect_error, lib, read, write

TILE = 4096  # kSortTile

# Satır, blok ve parça sınırlarının iki yanı. Sonuncusu 257 parçadır: scan_tiles ikinci tura geçer.
SIZES = [1, 31, 33, 255, 257, TILE - 1, TILE, TILE + 1, 50_000, 256 * TILE + 1]


def check_sorted(a, keys):
    """keys sıralamadan önceki anahtarlardır. Python'un sıralaması da kararlıdır, yani doğru sonuç tek."""
    n = len(keys)
    expected = sorted(range(n), key=keys.__getitem__)
    assert read(a, a.order, n) == array("I", expected), "order yanlış"
    assert read(a, a.keys, n) == array("I", [keys[i] for i in expected]), "keys yanlış"


def key_sets(n):
    rng = random.Random(n)
    yield "rastgele", [rng.getrandbits(32) for _ in range(n)]
    yield "çok tekrarlı", rng.choices((0, 1, 0xFFFFFFFF), k=n)  # kararlılık; son basamak dolguyla ortak
    yield "hepsi aynı", [7] * n
    yield "ters sıralı", range(n, 0, -1)


def test_sort():
    for n in SIZES:
        with arena(n, 0, 1) as a:
            for label, keys in key_sets(n):
                write(a, a.keys, array("I", keys))
                write(a, a.order, array("I", range(n)))
                lib.sort_morton_keys(a)
                try:
                    check_sorted(a, keys)
                except AssertionError as e:
                    raise AssertionError(f"{n} cisim, {label}: {e}") from None
            for name in ("keys", "order", "sort_keys", "sort_order"):
                assert not any(read(a, getattr(a, name), a.stride)[n:]), f"{name}: son cismin ötesine yazılmış"
        print(f"{n} cisim: sıralama doğru")


def morton(cell):
    """Bitleri tek tek yerleştirir; GPU'daki maskeli yöntemden bağımsızdır."""
    return sum((c >> bit & 1) << (3 * bit + axis) for axis, c in enumerate(cell) for bit in range(10))


def cell_of(position, origin, size):
    t = (position - origin) / size
    return int(min(t, 1023)) if t > 0 else 0  # NaN de 0. hücreye düşer


def test_spatial_hash():
    # 1/64'ün katları float32'de tam temsil edildiği için beklenen hücrede yuvarlama payı yoktur.
    # Izgara 512 birim; noktalar onun iki yanından da taşar.
    origin, size = (-256.0, -128.0, 0.0), 0.5
    rng = random.Random(0)
    points = [[rng.randrange(-50_000, 50_000) / 64 for _ in range(3)] for _ in range(5000)]
    points[0] = origin
    points[1] = [o + 512 - 1 / 64 for o in origin]  # son hücrenin içi
    points[2] = [o + 512 for o in origin]  # ızgaranın hemen dışı
    points[3] = [math.inf, -math.inf, math.nan]
    keys = [morton([cell_of(p, o, size) for p, o in zip(point, origin)]) for point in points]

    with arena(len(points), 10, 5) as a:
        rest = (a.keys - a.base) // 4  # havuzda anahtarlardan önceki her şey: durum, adjoint, checkpoint
        write(a, a.base, array("I", range(rest)))
        for axis in range(3):
            write(a, a.x + 4 * axis * a.stride, array("f", [point[axis] for point in points]))
        before = read(a, a.base, rest)

        lib.compute_spatial_hash(a, *origin, size)
        assert read(a, a.keys, len(points)) == array("I", keys), "Morton anahtarları yanlış"
        assert read(a, a.order, len(points)) == array("I", range(len(points))), "order başlatılmamış"
        lib.sort_morton_keys(a)
        check_sorted(a, keys)
        assert read(a, a.base, rest) == before, "durum dizilerine yazılmış"
    print(f"{len(points)} cisim: uzamsal hash doğru")


def test_errors():
    expect_error("arena->base != nullptr", lib.sort_morton_keys, Arena())
    with arena(10, 0, 1) as a:
        for size in (0.0, -1.0, math.nan):
            expect_error("cell_size > 0", lib.compute_spatial_hash, a, 0.0, 0.0, 0.0, size)


if __name__ == "__main__":
    test_sort()
    test_spatial_hash()
    test_errors()
    print("Uzamsal hash ve Morton sıralaması doğrulandı.")
