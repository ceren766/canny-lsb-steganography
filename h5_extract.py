"""
H5: Veri çıkarma (Extraction) ve AES-256-GCM deşifreleme.

Alıcı yalnızca stego-görüntüyü ve parolayı bilir:
  1. pixel & 0xFC referansından gömme haritası ve parolaya bağlı sıra yeniden üretilir;
     ilk pikselin LSB'sinden mod bayrağı (1 veya 2 bit) okunur.
  2. İlk 32 bit okunur -> şifreli paketin uzunluğu (bayt).
  3. Kalan bitler okunur, baytlara çevrilir, AES-GCM ile çözülür ve doğrulanır.
Yanlış parola farklı bir gezme sırası ve farklı bir anahtar üretir; GCM etiketi
uyuşmadığı için ValueError fırlatılır.
"""

import struct

import numpy as np

from h3_aes_capacity import HEADER_LEN, bits_to_bytes, decrypt_message
from h4_embed import pixel_order, read_bits, slots_for_mode


def extract_payload_bits(stego: np.ndarray, password: str, **map_kw) -> np.ndarray:
    P, hflag, _ = pixel_order(stego, password, **map_kw)
    if P.size < 2:
        raise ValueError("Görüntüde gömme haritası bulunamadı.")
    mode = int(stego.ravel()[P[0]] & 1) + 1          # mod bayrağı
    flat, bitpos = slots_for_mode(P, hflag, mode)
    header_bits = HEADER_LEN * 8
    if flat.size < header_bits:
        raise ValueError("Görüntüde başlık için yeterli yuva yok.")
    (length,) = struct.unpack(">I", bits_to_bytes(read_bits(stego, flat, bitpos, header_bits)))
    total = header_bits + 8 * length
    if total > flat.size:
        raise ValueError("Başlıktaki uzunluk kapasiteyi aşıyor (yanlış parola veya bozuk görüntü).")
    return read_bits(stego, flat, bitpos, total)


def extract_message(stego: np.ndarray, password: str, **map_kw) -> bytes:
    bits = extract_payload_bits(stego, password, **map_kw)
    packet = bits_to_bytes(bits)[HEADER_LEN:]
    return decrypt_message(packet, password)


def ber(a: np.ndarray, b: np.ndarray) -> float:
    """Bit hata oranı (Bit Error Rate)."""
    n = min(a.size, b.size)
    return float(np.mean(a[:n] != b[:n])) if n else 1.0
