"""
H4: Doku ve kenar farkındalıklı, uyarlanabilir bit derinlikli LSB gömme (Embedding).

Projeye özgü katkılar:
  K1 - Gömme haritası: Canny kenar maskesi 3x3 morfolojik genişletme ile kalınlaştırılır.
       Haritadaki her piksele Sobel gradyan büyüklüğü ve LBP/VAR doku kontrastından bir
       puan verilir; veri önce en dokulu / en güçlü kenarlı piksellere gömülür.
  K2 - Yüke göre uyarlanabilir bit derinliği: yük 1 bitlik kapasiteye sığıyorsa her piksele
       1 bit yazılır; sığmıyorsa puanı üst yarıda olan piksellere 2 LSB, diğerlerine 1 LSB.
       Seçilen mod, sıradaki ilk pikselin LSB'sindeki bayrakla alıcıya bildirilir.
  K3 - Parolaya bağlı gezme sırası: aynı puan grubundaki pikseller, paroladan PBKDF2 ile
       türetilen bir tohumla karıştırılır.

Senkronizasyon: Harita, iki LSB'si sıfırlanmış (pixel & 0xFC) referans görüntüden
hesaplanır. Gömme yalnızca bit-0 ve bit-1'i değiştirdiği için alıcı stego-görüntüden
aynı referansı, dolayısıyla aynı haritayı ve aynı sırayı elde eder (H2'deki 0xFE
ön-maskelemenin 2 bite genişletilmiş hâli).
"""

import cv2
import numpy as np
from Crypto.Hash import SHA256
from Crypto.Protocol.KDF import PBKDF2
from skimage.feature import local_binary_pattern

from h2_canny_mask import get_adaptive_canny_mask
from h3_aes_capacity import CapacityError, build_payload, bytes_to_bits, encrypt_message

ORDER_SALT = b"YZM209-gezme-sirasi"
ORDER_ITER = 50_000


def reference_image(gray: np.ndarray) -> np.ndarray:
    """İki LSB'si sıfırlanmış referans görüntü (gömmeden etkilenmez)."""
    return np.bitwise_and(gray, 0xFC)


def _rank01(values: np.ndarray) -> np.ndarray:
    """Değerleri 0-1 aralığında sıra (rank) puanına çevirir."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(values.size)
    return ranks / max(1, values.size - 1)


def _order_rng(password: str) -> np.random.Generator:
    seed = PBKDF2(password.encode("utf-8"), ORDER_SALT, dkLen=8,
                  count=ORDER_ITER, hmac_hash_module=SHA256)
    return np.random.default_rng(int.from_bytes(seed, "big"))


def pixel_order(gray: np.ndarray, password: str, dilate: int = 3,
                texture: bool = True, shuffle: bool = True):
    """
    Gömme haritasındaki pikselleri gezme sırasıyla döndürür.
    Dönüş: (P, high, info) -> P: düz piksel indeksleri, high: 2 bit taşıyabilir mi?
    Sıra: önce yüksek puanlı grup, sonra düşük puanlı grup; her grup kendi içinde
    paroladan türetilen tohumla karıştırılır (K3).
    """
    ref = reference_image(gray)
    edges, thr = get_adaptive_canny_mask(ref)
    mask = edges > 0
    if dilate and dilate > 1:
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((dilate, dilate), np.uint8)) > 0

    idx = np.flatnonzero(mask)                      # satır sırasıyla harita pikselleri
    blurred = cv2.GaussianBlur(ref, (5, 5), 0).astype(np.float64)
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy).ravel()[idx]
    if texture:
        lbp_var = np.nan_to_num(local_binary_pattern(ref, P=8, R=1, method="var")).ravel()[idx]
        score = 0.5 * _rank01(grad) + 0.5 * _rank01(lbp_var)
    else:
        score = _rank01(grad)
    high = score >= np.median(score) if idx.size else np.zeros(0, bool)

    rng = _order_rng(password) if shuffle else None
    parts = []
    for sel in (high, ~high):
        g_idx, g_score = idx[sel], score[sel]
        if rng is not None:
            g_idx = g_idx[rng.permutation(g_idx.size)]
        else:
            g_idx = g_idx[np.argsort(-g_score, kind="stable")]
        parts.append(g_idx)
    P = np.concatenate(parts)
    hflag = np.concatenate([np.ones(parts[0].size, bool), np.zeros(parts[1].size, bool)])
    info = {"esikler": thr, "harita_piksel": int(idx.size), "iki_bitlik_piksel": int(parts[0].size)}
    return P, hflag, info


def slots_for_mode(P: np.ndarray, hflag: np.ndarray, mode: int):
    """
    Veri yuvaları. P[0] mod bayrağına ayrılır (her zaman 1 bit). Kalan pikseller:
      mod 1 -> her piksele 1 bit;  mod 2 -> yüksek puanlı piksellere 2 bit, diğerlerine 1 bit (K2).
    """
    rest, hrest = P[1:], hflag[1:]
    if mode == 1:
        return rest, np.zeros(rest.size, np.uint8)
    reps = np.where(hrest, 2, 1)
    flat = np.repeat(rest, reps)
    bitpos = np.concatenate([np.arange(r) for r in reps]).astype(np.uint8) if rest.size else np.zeros(0, np.uint8)
    return flat, bitpos


def build_embedding_map(gray: np.ndarray, password: str, mode: int = 2, **kw):
    """Verilen mod için (flat, bitpos, info). info['kapasite_bit'] = 2 bit modundaki en yüksek kapasite."""
    P, hflag, info = pixel_order(gray, password, **kw)
    flat, bitpos = slots_for_mode(P, hflag, mode)
    cap2 = int(max(0, P.size - 1) + hflag[1:].sum())
    info.update({"kapasite_bit": cap2, "kapasite_bpp": cap2 / gray.size,
                 "tek_bit_kapasite": int(max(0, P.size - 1))})
    return flat, bitpos, info


def write_bits(gray: np.ndarray, flat: np.ndarray, bitpos: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Bitleri verilen yuvalara yazar (yalnızca bit-0 / bit-1 değişir)."""
    n = bits.size
    out = gray.copy().ravel()
    f, b = flat[:n], bitpos[:n]
    bits = bits.astype(np.uint8)
    for k in (0, 1):  # 2 bitlik piksel iki kez geçtiği için bit konumları ayrı ayrı yazılır
        sel = b == k
        out[f[sel]] = (out[f[sel]] & np.uint8(0xFF ^ (1 << k))) | (bits[sel] << k)
    return out.reshape(gray.shape)


def read_bits(gray: np.ndarray, flat: np.ndarray, bitpos: np.ndarray, n: int) -> np.ndarray:
    v = gray.ravel()
    return ((v[flat[:n]] >> bitpos[:n]) & 1).astype(np.uint8)


def embed_bits(cover: np.ndarray, bits: np.ndarray, password: str, allow_two_bit: bool = True, **kw):
    """
    Yüke göre uyarlanabilir gömme: yük 1 bitlik kapasiteye sığıyorsa her piksele yalnızca
    1 bit yazılır (daha yüksek PSNR); sığmıyorsa yüksek puanlı piksellere 2 bit yazılır.
    Seçilen mod P[0] pikselinin LSB'sindeki bayrakla alıcıya bildirilir.
    """
    P, hflag, info = pixel_order(cover, password, **kw)
    cap1 = max(0, P.size - 1)
    cap2 = cap1 + int(hflag[1:].sum()) if allow_two_bit else cap1
    if bits.size > cap2:
        raise CapacityError(f"Kapasite aşıldı: {bits.size} bit gerekli, {cap2} bit var.")
    mode = 1 if bits.size <= cap1 else 2
    flat, bitpos = slots_for_mode(P, hflag, mode)
    stego = write_bits(cover, flat, bitpos, bits)
    stego = write_bits(stego, P[:1], np.zeros(1, np.uint8), np.array([mode - 1], np.uint8))
    info.update({"mod": mode, "kullanilan_bit": int(bits.size), "kapasite_bit": cap2,
                 "kapasite_bpp": cap2 / cover.size})
    return stego, info


def embed_message(cover: np.ndarray, plaintext: bytes, password: str, **map_kw):
    """Şifrele (H3) -> başlık ekle -> bitlere çevir -> harita yuvalarına göm."""
    bits = bytes_to_bits(build_payload(encrypt_message(plaintext, password)))
    return embed_bits(cover, bits, password, **map_kw)


def max_plaintext_bytes(cover: np.ndarray, password: str, **map_kw) -> int:
    from h3_aes_capacity import OVERHEAD
    _, _, info = build_embedding_map(cover, password, mode=2, **map_kw)
    return max(0, info["kapasite_bit"] // 8 - OVERHEAD)


if __name__ == "__main__":
    import os, sys
    base = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base, "data", "standart", "lena.png")
    cover = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    msg = "Samsun Universitesi - YZM209 gizli mesaj testi.".encode()
    stego, info = embed_message(cover, msg, "YZM209-gizli-parola")
    out = os.path.join(base, "sonuclar", "stego_" + os.path.basename(path))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, stego)
    print(info)
    print("Stego-görüntü:", out)
