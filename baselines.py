"""
Karşılaştırma için LSB gömme yöntemleri (H6).
Hepsi aynı bit dizisini alır ve stego-görüntü döndürür.

  sirali_lsb   : Satır sırasıyla ilk n pikselin LSB'si (klasik LSB).
  rastgele_lsb : Tüm pikseller arasından parolaya bağlı rastgele n pikselin LSB'si.
  canny_lsb    : H2 kenar maskesi (0xFE ön-maskeleme), satır sırasıyla, 1 bit (literatürdeki
                 kenar tabanlı LSB'nin genişletilmemiş hâli).
  onerilen     : H4 (genişletilmiş harita + LBP/Sobel puanı + 1/2 bit + parolaya bağlı sıra).
"""

import numpy as np

from h2_canny_mask import get_adaptive_canny_mask
from h3_aes_capacity import CapacityError
from h4_embed import _order_rng, build_embedding_map, embed_bits

PASSWORD = "YZM209-gizli-parola"


def _lsb_write(gray, idx, bits):
    out = gray.copy().ravel()
    out[idx] = (out[idx] & 0xFE) | bits.astype(np.uint8)
    return out.reshape(gray.shape)


def sirali_lsb(gray, bits, password=PASSWORD):
    if bits.size > gray.size:
        return None
    return _lsb_write(gray, np.arange(bits.size), bits)


def rastgele_lsb(gray, bits, password=PASSWORD):
    if bits.size > gray.size:
        return None
    idx = _order_rng(password).permutation(gray.size)[:bits.size]
    return _lsb_write(gray, idx, bits)


def canny_lsb(gray, bits, password=PASSWORD):
    edges, _ = get_adaptive_canny_mask(gray)
    idx = np.flatnonzero(edges)
    if bits.size > idx.size:
        return None
    return _lsb_write(gray, idx[:bits.size], bits)


def onerilen(gray, bits, password=PASSWORD):
    try:
        return embed_bits(gray, bits, password)[0]
    except CapacityError:
        return None


METHODS = {
    "Sıralı LSB": sirali_lsb,
    "Rastgele LSB": rastgele_lsb,
    "Canny-LSB": canny_lsb,
    "Önerilen": onerilen,
}


def capacity_bits(name, gray, password=PASSWORD):
    if name in ("Sıralı LSB", "Rastgele LSB"):
        return gray.size
    if name == "Canny-LSB":
        return int(np.count_nonzero(get_adaptive_canny_mask(gray)[0]))
    return int(build_embedding_map(gray, password)[2]["kapasite_bit"])
