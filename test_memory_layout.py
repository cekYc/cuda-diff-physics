"""Havuzun GPU'daki bellek düzenini doğrular.

    python test_memory_layout.py
"""

import ctypes as C
import os
from array import array

from engine import Arena, ArenaConfig, arena, expect_error, lib, read, write

driver = C.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")

# Beklenen düzen, C++ kodundan bağımsız yazılmıştır: (dizi, cisim başına float), havuzdaki sırayla.
STATE = [("x", 3), ("v", 3), ("q", 4), ("w", 3)]
FIELDS = STATE + [("adj_" + name, components) for name, components in STATE]

CASES = [  # cisim, adım, K, şekil, çift -> stride, checkpoint, sıralama parçası, pair_stride
    ((1, 1, 1, 1, 1), 32, 2, 1, 32),
    ((32, 10, 3, 2, 32), 32, 4, 1, 32),  # checkpoint'ler: 0, 3, 6, 9. adımlar
    ((33, 100, 10, 1, 33), 64, 11, 1, 64),  # 0, 10, ..., 100. adımlar
    ((5000, 8, 4, 7, 9000), 5024, 3, 2, 9024),
]


def allocation_of(ptr):
    """Kütüphaneye değil sürücüye sorar: ptr'yi içeren ayırmanın (başlangıç adresi, bayt boyutu)."""
    base, size = C.c_uint64(), C.c_size_t()
    err = driver.cuMemGetAddressRange_v2(C.byref(base), C.byref(size), C.c_uint64(ptr))
    assert err == 0, f"cuMemGetAddressRange hata kodu: {err}"
    return base.value, size.value


def check_layout(config, stride, num_checkpoints, num_tiles, pair_stride):
    num_shapes = config[3]
    with arena(*config) as a:
        assert (a.stride, a.num_checkpoints, a.num_tiles) == (stride, num_checkpoints, num_tiles)
        assert a.pair_stride == pair_stride

        sizes = [(name, components * stride) for name, components in FIELDS]
        sizes += [("checkpoints", 13 * num_checkpoints * stride)]
        sizes += [(name, stride) for name in ("keys", "order", "sort_keys", "sort_order")]
        sizes += [("digit_counts", 256 * num_tiles), ("digit_totals", 256)]
        sizes += [("shape", stride), ("shapes", 1536 // 4 * num_shapes)]
        sizes += [(name, pair_stride) for name in ("pair_a", "pair_b", "contact_count")]
        sizes += [("contact_normal", 3 * pair_stride), ("contact_point", 4 * 3 * pair_stride)]
        sizes += [("contact_depth", 4 * pair_stride)]
        regions, total = [], 0  # (dizi, ofset, eleman sayısı); her eleman 4 bayt
        for name, count in sizes:
            regions.append((name, total, count))
            total += count
        assert a.total_bytes == 4 * total

        # Her işaretçi doğru ofsette, 128 bayta hizalı ve son elemanına kadar aynı tek ayırmanın içinde.
        for name, start, count in regions:
            ptr = getattr(a, name)
            assert ptr == a.base + 4 * start, name
            assert ptr % 128 == 0, name
            last = ptr + 4 * count - 4
            assert allocation_of(ptr) == allocation_of(last) == (a.base, a.total_bytes), name

        # Yönelimler (0, 0, 0, 1), gerisi sıfır başlar. q'nun w'si havuzda x, v ve q'nun ilk üçünden sonradır.
        fresh = array("I", bytes(4 * total))
        fresh[9 * stride : 10 * stride] = array("I", [0x3F800000]) * stride
        assert read(a, a.base, total) == fresh, "havuz sıfırlanmamış"

        # Her diziyi kendi işaretçisinden doldur, sonra havuzu baştan sona ham oku: çakışan ya da
        # kaymış bir dizi 1, 2, 3, ... sırasını bozar.
        words = array("I", range(1, total + 1))
        for name, start, count in regions:
            write(a, getattr(a, name), words[start : start + count])
        assert read(a, a.base, total) == words, "diziler çakışıyor ya da kaymış"

        print(f"{config[0]} cisim, {config[1]} adım, K={config[2]}, {num_shapes} şekil, {config[4]} çift: "
              f"stride {stride}, {num_checkpoints} checkpoint, {a.total_bytes} bayt @ {a.base:#x}")
        print("   ", " ".join(f"{name}+{4 * start}" for name, start, _ in regions))


def test_layout():
    # Açık kalan bu havuz, sürücünün belleği işletim sistemine geri verip sıfırlatmasını önler. Böylece
    # her havuz öncekinin deseniyle kirli bellek alır ve sıfırlama denetimi gerçekten bir şey sınar.
    with arena(1):
        for case in CASES:
            check_layout(*case)


def test_errors():
    expect_error("num_bodies > 0", lib.arena_create, Arena(), ArenaConfig(0, 10, 1, 1, 1))
    expect_error("checkpoint_interval > 0", lib.arena_create, Arena(), ArenaConfig(10, 10, 0, 1, 1))
    expect_error("num_shapes > 0", lib.arena_create, Arena(), ArenaConfig(10, 10, 1, 0, 1))
    expect_error("max_pairs > 0", lib.arena_create, Arena(), ArenaConfig(10, 10, 1, 1, 0))
    huge = ArenaConfig(1 << 20, 100_000, 1, 1, 1)  # ~5 TB
    expect_error("MiB of VRAM is free", lib.arena_create, Arena(), huge)

    with arena(10, 10, 5) as a:
        expect_error("arena->base == nullptr", lib.arena_create, a, ArenaConfig(10, 10, 5, 1, 1))  # eski havuz sızardı
        expect_error("contains", read, a, a.base, a.total_bytes // 4 + 1)
        expect_error("contains", write, a, a.base - 4, array("I", [0]))


if __name__ == "__main__":
    test_layout()
    test_errors()
    print("Bellek düzeni doğrulandı.")
