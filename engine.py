"""Motor kütüphanesinin ctypes arayüzü; test betikleri bunu kullanır (yalnızca standart kütüphane).

Derleme, Windows ("x64 Native Tools" komut istemi; nvcc cl.exe'yi PATH'te arar):
    nvcc -O2 -shared -o engine.dll arena_allocator.cu shape.cu spatial_sort.cu contact.cu
Derleme, Linux:
    nvcc -O2 -shared -Xcompiler -fPIC -o engine.so arena_allocator.cu shape.cu spatial_sort.cu contact.cu
"""

import ctypes as C
import os
import sys
from array import array
from contextlib import contextmanager
from pathlib import Path

LIB_PATH = Path(__file__).resolve().with_name("engine.dll" if os.name == "nt" else "engine.so")

POINTERS = [
    "x", "v", "q", "w", "adj_x", "adj_v", "adj_q", "adj_w", "checkpoints",
    "keys", "order", "sort_keys", "sort_order", "digit_counts", "digit_totals",
    "shape", "shapes", "pair_a", "pair_b",
    "contact_count", "contact_normal", "contact_point", "contact_depth", "base",
]  # fmt: skip
COUNTS = [
    "num_bodies", "stride", "num_checkpoints", "checkpoint_interval", "num_tiles",
    "num_shapes", "max_pairs", "pair_stride", "num_pairs",
]  # fmt: skip
CONFIG = ["num_bodies", "num_steps", "checkpoint_interval", "num_shapes", "max_pairs"]


class Arena(C.Structure):  # arena_allocator.cuh'daki struct Arena
    _fields_ = (
        [(name, C.c_void_p) for name in POINTERS]
        + [("total_bytes", C.c_size_t)]
        + [(name, C.c_uint32) for name in COUNTS]
        + [("max_bound", C.c_float)]
    )


class ArenaConfig(C.Structure):  # arena_allocator.cuh'daki struct ArenaConfig
    _fields_ = [(name, C.c_uint32) for name in CONFIG]


if not LIB_PATH.exists():
    sys.exit(f"{LIB_PATH} yok; önce derleyin (komut engine.py'nin başında).")
lib = C.CDLL(str(LIB_PATH))
lib.arena_struct_bytes.restype = C.c_size_t
if lib.arena_struct_bytes() != C.sizeof(Arena):
    sys.exit(f"{LIB_PATH.name} eski; yeniden derleyin (komut engine.py'nin başında).")


def raise_on_error(err, func, args):
    if err:
        raise RuntimeError(lib.arena_last_error().decode(errors="replace"))


lib.arena_last_error.restype = C.c_char_p
for func, argtypes in [
    (lib.arena_create, [C.POINTER(Arena), C.POINTER(ArenaConfig)]),
    (lib.arena_destroy, [C.POINTER(Arena)]),
    (lib.arena_read, [C.POINTER(Arena), C.c_void_p, C.c_void_p, C.c_size_t]),
    (lib.arena_write, [C.POINTER(Arena), C.c_void_p, C.c_void_p, C.c_size_t]),
    (lib.compute_spatial_hash, [C.POINTER(Arena)] + [C.c_float] * 4),
    (lib.sort_morton_keys, [C.POINTER(Arena)]),
    (lib.find_pairs, [C.POINTER(Arena)]),
    (lib.set_shape, [C.POINTER(Arena), C.c_uint32, C.c_void_p, C.c_uint32, C.c_float]),
    (lib.compute_contacts, [C.POINTER(Arena)]),
]:
    func.argtypes, func.errcheck = argtypes, raise_on_error


@contextmanager
def arena(num_bodies, num_steps=0, interval=1, num_shapes=1, max_pairs=1):
    a = Arena()
    lib.arena_create(a, ArenaConfig(num_bodies, num_steps, interval, num_shapes, max_pairs))
    try:
        yield a
    finally:
        lib.arena_destroy(a)


def read(a, ptr, count, typecode="I"):
    """GPU'dan 4 baytlık count eleman okur; typecode uint32 için 'I', float için 'f'."""
    words = array(typecode, bytes(4 * count))
    lib.arena_read(a, words.buffer_info()[0], ptr, 4 * count)
    return words


def write(a, ptr, words):
    """4 baytlık elemanlardan oluşan bir array'i ('I' ya da 'f') GPU'ya yazar."""
    lib.arena_write(a, ptr, words.buffer_info()[0], 4 * len(words))


def sphere(radius):
    return [(0, 0, 0)], radius


def capsule(half_length, radius):
    """Ekseni z boyunca."""
    return [(0, 0, -half_length), (0, 0, half_length)], radius


def box(hx, hy, hz):
    return [(x, y, z) for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], 0


def set_shape(a, index, vertices, radius=0):
    """Şekli köşe listesi ve yarıçapla tanımlar; ör. set_shape(a, 0, *box(1, 1, 1))."""
    flat = array("f", [c for vertex in vertices for c in vertex])
    lib.set_shape(a, index, flat.buffer_info()[0], len(vertices), radius)


def expect_error(text, func, *args):
    try:
        func(*args)
    except RuntimeError as e:
        assert text in str(e), e
    else:
        raise AssertionError(f"hata bekleniyordu: {text}")
