"""
H4 / H5 (frekans alanı): 8x8 blok DCT ve 2 seviyeli Haar dalgacık (DWT) katsayılarına
niceleme indeksi modülasyonu (QIM) ile gömme ve çıkarma.

Sayısal görüntü işleme bileşenleri:
  - Renk uzayı dönüşümü: renkli görüntü RGB -> YCbCr; veri yalnızca parlaklık (Y) kanalına gömülür.
    (JPEG renk kanallarını alt örneklediği ve göz parlaklıktaki ince dokuyu ayırt edemediği için.)
  - Ayrık Kosinüs Dönüşümü (DCT): JPEG'deki gibi 8x8 bloklar; düşük frekans (DC ve ilk katsayılar)
    görünür yapıyı, yüksek frekans gürültü ve JPEG'in sildiği ayrıntıyı taşır. Veri, ikisinin arasındaki
    düşük-orta frekans AC katsayılarına konur: (0,1), (1,0), (1,1), (0,2), (2,0). Bu bant, JPEG'in
    en ince nicelediği bölgedir; orta frekans bandına (1,2), (2,1), (2,2), (3,1) göre aynı Δ ile
    JPEG'e daha dayanıklıdır (karşılaştırma: h6_frekans_analizi.py).
  - Ayrık Dalgacık Dönüşümü (Haar DWT): görüntü LL, LH, HL, HH alt bantlarına ayrılır; veri 2. seviyenin
    yatay (LH2) ve dikey (HL2) ayrıntı bantlarına konur.
  - QIM: katsayı, bitin değerine göre Δ adımlı iki ızgaradan birine yuvarlanır. Alıcı katsayının hangi
    ızgaraya yakın olduğuna bakar; böylece Δ/4'ten küçük bozulmalar (ör. hafif JPEG) bitleri değiştirmez.
  - Tekrar kodu: her bit r kez, paroladan türetilen karışık sırayla farklı bölgelere yazılır; alıcı
    çoğunluk oyu kullanır (yerel bozulmalara karşı).
"""

import numpy as np

from h3_aes_capacity import (CapacityError, HEADER_LEN, bits_to_bytes, build_payload, bytes_to_bits,
                             decrypt_message, encrypt_message)
from h4_embed import _order_rng

DCT_COEFFS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]          # düşük-orta frekans (varsayılan)
DCT_COEFFS_ORTA = [(1, 2), (2, 1), (2, 2), (3, 1)]             # orta frekans (karşılaştırma)
DEFAULTS = {"dct": {"delta": 16.0, "rep": 3}, "dwt": {"delta": 13.0, "rep": 3}}


# ------------------------------------------------------------------ renk uzayı
def rgb_to_ycbcr(img):
    """BGR (OpenCV sırası) uint8 -> Y, Cb, Cr (float64, ITU-R BT.601)."""
    b, g, r = [img[..., i].astype(np.float64) for i in range(3)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    r = y + 1.402 * (cr - 128)
    g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
    b = y + 1.772 * (cb - 128)
    return np.clip(np.round(np.stack([b, g, r], axis=-1)), 0, 255).astype(np.uint8)


def luminance(img):
    """Gri görüntüde kendisi, renkli görüntüde YCbCr'nin Y kanalı."""
    return img.astype(np.float64) if img.ndim == 2 else rgb_to_ycbcr(img)[0]


def replace_luminance(img, y_new):
    if img.ndim == 2:
        return np.clip(np.round(y_new), 0, 255).astype(np.uint8)
    _, cb, cr = rgb_to_ycbcr(img)
    return ycbcr_to_rgb(y_new, cb, cr)


# ------------------------------------------------------------------ dönüşümler
def _dct_matrix(n=8):
    k = np.arange(n)
    m = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m

D8 = _dct_matrix()


def block_dct(y):
    """(H, W) -> (H/8, W/8, 8, 8) blok DCT katsayıları (ortonormal, JPEG ile aynı taban)."""
    h, w = y.shape[0] // 8 * 8, y.shape[1] // 8 * 8
    blocks = y[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    return np.einsum("ij,abjk,lk->abil", D8, blocks, D8)


def block_idct(coefs, y_full):
    out = y_full.copy()
    blocks = np.einsum("ji,abjk,kl->abil", D8, coefs, D8)
    a, b = coefs.shape[:2]
    out[:a * 8, :b * 8] = blocks.transpose(0, 2, 1, 3).reshape(a * 8, b * 8)
    return out


def haar2(x):
    """Tek seviye 2B Haar DWT (ortonormal). Dönüş: LL, (LH, HL, HH)."""
    a, b = x[0::2, 0::2], x[0::2, 1::2]
    c, d = x[1::2, 0::2], x[1::2, 1::2]
    return (a + b + c + d) / 2, ((a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2)


def ihaar2(ll, bands):
    lh, hl, hh = bands
    x = np.empty((ll.shape[0] * 2, ll.shape[1] * 2))
    x[0::2, 0::2] = (ll + lh + hl + hh) / 2
    x[0::2, 1::2] = (ll - lh + hl - hh) / 2
    x[1::2, 0::2] = (ll + lh - hl - hh) / 2
    x[1::2, 1::2] = (ll - lh - hl + hh) / 2
    return x


# ------------------------------------------------------------------ katsayı yuvaları
def get_coeffs(y, domain):
    """Gömmede kullanılan katsayıları düz bir vektör olarak döndürür."""
    if domain == "dct":
        c = block_dct(y)
        return np.stack([c[:, :, i, j] for i, j in DCT_COEFFS], axis=-1).ravel()
    h, w = y.shape[0] // 4 * 4, y.shape[1] // 4 * 4
    ll1, _ = haar2(y[:h, :w])
    _, (lh2, hl2, _) = haar2(ll1)
    return np.concatenate([lh2.ravel(), hl2.ravel()])


def set_coeffs(y, domain, vec):
    if domain == "dct":
        c = block_dct(y)
        v = vec.reshape(c.shape[0], c.shape[1], len(DCT_COEFFS))
        for k, (i, j) in enumerate(DCT_COEFFS):
            c[:, :, i, j] = v[..., k]
        return block_idct(c, y)
    h, w = y.shape[0] // 4 * 4, y.shape[1] // 4 * 4
    ll1, b1 = haar2(y[:h, :w])
    ll2, (lh2, hl2, hh2) = haar2(ll1)
    n = lh2.size
    lh2, hl2 = vec[:n].reshape(lh2.shape), vec[n:].reshape(hl2.shape)
    out = y.copy()
    out[:h, :w] = ihaar2(ihaar2(ll2, (lh2, hl2, hh2)), b1)
    return out


def slot_count(shape, domain):
    h, w = shape[:2]
    if domain == "dct":
        return (h // 8) * (w // 8) * len(DCT_COEFFS)
    return 2 * (h // 4) * (w // 4)


# ------------------------------------------------------------------ QIM
def qim_embed(c, bits, delta):
    off = bits * (delta / 2)
    return np.round((c - off) / delta) * delta + off


def qim_detect(c, delta):
    """Sert karar: katsayının hangi ızgaraya yakın olduğu (0/1)."""
    return (qim_soft(c, delta) > 0).astype(np.uint8)


def qim_soft(c, delta):
    """Yumuşak karar: (+1 kesin 1 ... -1 kesin 0). Tekrarların toplamı çoğunluk oyundan daha güvenilirdir."""
    d0 = np.abs(c - qim_embed(c, np.zeros_like(c), delta))
    d1 = np.abs(c - qim_embed(c, np.ones_like(c), delta))
    return (d0 - d1) / (np.asarray(delta) / 2)


# ------------------------------------------------------------------ gömme / çıkarma
def capacity_bits(img, domain="dct", rep=None):
    rep = rep or DEFAULTS[domain]["rep"]
    return slot_count(img.shape, domain) // rep


def embed_bits(img, bits, password, domain="dct", delta=None, rep=None):
    delta = delta or DEFAULTS[domain]["delta"]
    rep = rep or DEFAULTS[domain]["rep"]
    y = luminance(img)
    n_slots = slot_count(img.shape, domain)
    if bits.size * rep > n_slots:
        raise CapacityError(f"Kapasite aşıldı: {bits.size} bit gerekli, {n_slots // rep} bit var.")
    order = _order_rng(password).permutation(n_slots)[:bits.size * rep]
    coeffs = get_coeffs(y, domain)
    coeffs[order] = qim_embed(coeffs[order], np.repeat(bits, rep).astype(np.float64), delta)
    return replace_luminance(img, set_coeffs(y, domain, coeffs))


def extract_bits(img, n_bits, password, domain="dct", delta=None, rep=None):
    delta = delta or DEFAULTS[domain]["delta"]
    rep = rep or DEFAULTS[domain]["rep"]
    n_slots = slot_count(img.shape, domain)
    order = _order_rng(password).permutation(n_slots)[:n_bits * rep]
    soft = qim_soft(get_coeffs(luminance(img), domain)[order], delta).reshape(n_bits, rep)
    return (soft.sum(axis=1) > 0).astype(np.uint8)          # yumuşak çoğunluk oyu


HEADER_REP = 9


def _message_layout(n_slots, n_payload_bits):
    """Başlık (32 bit) 9 kez, yük ise kalan yuvalara sığan en büyük tekrar sayısıyla yazılır."""
    head = HEADER_LEN * 8 * HEADER_REP
    rep = (n_slots - head) // max(1, n_payload_bits)
    return head, rep


def message_capacity_bytes(img, domain="dct", min_rep=3):
    from h3_aes_capacity import OVERHEAD
    n = slot_count(img.shape, domain) - HEADER_LEN * 8 * HEADER_REP
    return max(0, n // min_rep // 8 - (OVERHEAD - HEADER_LEN))


def embed_message(img, plaintext, password, domain="dct", delta=None, min_rep=3):
    """
    Şifreli paketi gömer. Tüm katsayı yuvaları kullanılır: mesaj kısaldıkça her bit daha çok
    tekrarlanır ve dayanıklılık artar (kapasite - dayanıklılık takası otomatik).
    """
    delta = delta or DEFAULTS[domain]["delta"]
    packet = encrypt_message(plaintext, password)
    pbits = bytes_to_bits(packet)
    hbits = bytes_to_bits(build_payload(packet)[:HEADER_LEN])
    n_slots = slot_count(img.shape, domain)
    head, rep = _message_layout(n_slots, pbits.size)
    if rep < min_rep:
        raise CapacityError(f"Kapasite aşıldı: en fazla {message_capacity_bytes(img, domain, min_rep)} bayt.")
    order = _order_rng(password).permutation(n_slots)
    seq = np.concatenate([np.repeat(hbits, HEADER_REP), np.repeat(pbits, rep)]).astype(np.float64)
    y = luminance(img)
    coeffs = get_coeffs(y, domain)
    idx = order[:seq.size]
    coeffs[idx] = qim_embed(coeffs[idx], seq, delta)
    return replace_luminance(img, set_coeffs(y, domain, coeffs))


def extract_message(img, password, domain="dct", delta=None):
    import struct
    delta = delta or DEFAULTS[domain]["delta"]
    n_slots = slot_count(img.shape, domain)
    order = _order_rng(password).permutation(n_slots)
    coeffs = get_coeffs(luminance(img), domain)
    hsoft = qim_soft(coeffs[order[:HEADER_LEN * 8 * HEADER_REP]], delta).reshape(-1, HEADER_REP)
    (length,) = struct.unpack(">I", bits_to_bytes((hsoft.sum(1) > 0).astype(np.uint8)))
    head, rep = _message_layout(n_slots, 8 * length)
    if length == 0 or rep < 1:
        raise ValueError("Başlık geçersiz (yanlış parola veya bozuk görüntü).")
    idx = order[head:head + 8 * length * rep]
    psoft = qim_soft(coeffs[idx], delta).reshape(8 * length, rep)
    return decrypt_message(bits_to_bytes((psoft.sum(1) > 0).astype(np.uint8)), password)
