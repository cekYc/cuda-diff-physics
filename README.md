# cuda-diff-physics

CUDA ile sıfırdan yazılan, türevlenebilir bir katı cisim fizik motoru. Thrust ya da CUB gibi harici kütüphaneler kullanmaz.

*A differentiable rigid-body physics engine in plain CUDA, work in progress. Code comments and docs are in Turkish.*

**Durum:** Çarpışma algılama çalışıyor, ama cisimler henüz hareket etmiyor. Sırada temas kuvvetleri ve RK4 adımı var.

```mermaid
flowchart LR
    subgraph ileri["İleri geçiş"]
        direction TB
        hash["Uzamsal hash ✓"] --> sirala["Radix sıralama ✓"] --> temas["GJK/EPA temas ✓"] --> rk4["RK4 adımı"] --> kaydet["K adımda bir checkpoint"]
        kaydet -- "sonraki adım" --> hash
    end
    subgraph geri["Geri geçiş"]
        direction TB
        yukle["Checkpoint yükle"] --> oynat["K adımı yeniden oynat"] --> adjoint["Adjoint gradyanlar"]
        adjoint -- "önceki aralık" --> yukle
    end
    ileri --> kayip["Kayıp"] --> geri --> adam["Adam ile güncelle"]
```

## Şu an yapabildikleri

- **Bellek:** Her şey tek bir `cudaMalloc` havuzunda, bileşenleri 128 bayta hizalı SoA dizilerinde durur. Havuz geri geçişin checkpoint'lerini ve adjoint dizilerini de içerir.
- **Geniş faz:** Cisimler 30 bitlik Morton ızgarasına yerleşir, motorun kendi radix sıralamasıyla dizilir ve komşu hücrelerdeki çiftler bulunur.
- **Dar faz:** Her çift için temas normali, girişme derinliği ve en fazla dört temas noktası hesaplanır. Ayrık çekirdeklerde GJK, çok kenarlı şekillerde EPA, kutu gibi basit şekillerde olası bütün ayırma yönleri kullanılır.
- **Şekiller:** Bir şekil, en fazla 32 köşenin dışbükey zarfı ile bir yarıçaptır. Küre tek köşe, kapsül iki, kutu sekiz köşedir.
- **Tekrarlanabilirlik:** Aynı girdi bit bit aynı sonucu verir. Geri geçiş adımları yeniden oynatacağı için bu şart.

## Hız

RTX 3060 Laptop'ta, sıkı istiflenmiş cisimlerle bir adımın süresi:

| Sahne | Temas eden çift | Hash, sıralama ve çift arama | Temas |
|---|---:|---:|---:|
| 97 bin küre | 286 bin | 0,7 ms | 0,2 ms |
| 10 bin küp | 115 bin | 0,5 ms | 1,1 ms |
| 97 bin küp | 1,1 milyon | 1,0 ms | 11,4 ms |
| 97 bin karışık şekil | 239 bin | 1,0 ms | 5,8 ms |

## Derleme

Turing (RTX 20, GTX 16) ya da daha yeni bir NVIDIA ekran kartı, CUDA Toolkit ve onun desteklediği bir C++ derleyicisi gerekir. Windows 11, CUDA 13.5 ve Visual Studio 2026 Build Tools ile denendi; Linux henüz denenmedi.

Windows, "x64 Native Tools Command Prompt for VS" içinde:

```
nvcc -O2 -shared -o engine.dll arena_allocator.cu shape.cu spatial_sort.cu contact.cu
```

Linux:

```
nvcc -O2 -shared -Xcompiler -fPIC -o engine.so arena_allocator.cu shape.cu spatial_sort.cu contact.cu
```

## Testler

Python 3 yeter, ek paket gerekmez. Testler GPU'nun sonuçlarını Python'da bağımsız yazılmış hesaplarla karşılaştırır.

```
python test_memory_layout.py
python test_spatial_sort.py
python test_contacts.py
```

## Kullanım

Motor bir C arayüzü sunar; `engine.py` onu `ctypes` ile Python'a açar. Üst üste duran üç küpün temasları:

```python
from array import array

from engine import arena, box, lib, read, set_shape, write

with arena(num_bodies=3, max_pairs=16) as a:
    set_shape(a, 0, *box(0.5, 0.5, 0.5))
    # Konumlar x, y, z dizileri halinde durur; burada yalnızca z yazılıyor.
    write(a, a.x + 4 * 2 * a.stride, array("f", [0.0, 0.99, 1.98]))

    lib.compute_spatial_hash(a, -10, -10, -10, 2.0)  # ızgaranın alt köşesi ve hücre boyu
    lib.sort_morton_keys(a)
    lib.find_pairs(a)
    lib.compute_contacts(a)

    first, second = (read(a, pointer, a.num_pairs) for pointer in (a.pair_a, a.pair_b))
    count = read(a, a.contact_count, a.num_pairs)
    depth = read(a, a.contact_depth, a.num_pairs, "f")
    for i, j, n, d in zip(first, second, count, depth):
        print(f"{i} ile {j}: {n} temas noktası, derinlik {d:.3f}")
```

```
0 ile 1: 4 temas noktası, derinlik 0.010
1 ile 2: 4 temas noktası, derinlik 0.010
```

## Dosyalar

| Dosya | İçeriği |
|---|---|
| `arena_allocator.cuh`, `.cu` | Bellek havuzu, SoA düzeni, `CUDA_CHECK` makroları |
| `spatial_sort.cuh`, `.cu` | Uzamsal hash, radix sıralama, komşu çift arama |
| `shape.cuh`, `.cu` | Şekil tablosu; yüzlerin ve kenarların köşelerden bulunması |
| `contact.cuh`, `.cu` | GJK, EPA ve temas noktaları |
| `vec3.cuh` | Vektör ve kuaterniyon işlemleri |
| `engine.py` | Python arayüzü |

## Bilinen sınırlar

- Izgaranın hücreleri en büyük cisimden büyük olmak zorundadır. Boyutları çok farklı cisimler, özellikle zemin gibi dev bir kutu, çift aramayı yavaşlatır. Zemin ileride sonsuz düzlem olarak eklenecek.
- Izgara eksen başına 1024 hücredir. Dışarıda kalan cisimler sınır hücrelerinde toplanır.
- Dışbükey olmayan şekiller desteklenmez.

## Lisans

[PolyForm Strict 1.0.0](LICENSE). Kodu ticari olmayan amaçlarla indirip çalıştırabilir, inceleyebilir, eğitim ve araştırmada kullanabilirsin. Değiştirmek, ondan yeni bir şey türetmek, dağıtmak ya da ticari olarak kullanmak için yazılı izin gerekir.

*Source-available for noncommercial use only. Modification, redistribution and commercial use require written permission.*
