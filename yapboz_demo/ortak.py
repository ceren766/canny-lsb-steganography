"""
Yapboz demosu: ortak fonksiyonlar.

Eski projenin hiçbir dosyası değiştirilmez; gömme ve çıkarma için mevcut
Canny + LSB (h4_embed / h5_extract) ve AES-256-GCM (h3_aes_capacity) modülleri
olduğu gibi içe aktarılır.

Fikir
-----
1. Mesaj bir kez AES-256-GCM ile şifrelenir (mevcut encrypt_message).
2. Şifreli paket 5 veri parçasına bölünür, 6. parça bu 5'inin XOR'u (parite) olur
   (RAID-5 mantığı). Böylece 6 parçadan herhangi 5'i mesajı geri getirmeye yeter.
3. Stego görüntü 2x3 = 6 parçaya bölünür. Her parçaya, KENDİ Canny haritası ile
   (parça bazlı harita) mevcut LSB gömme kullanılarak o konumun verisi yazılır.
   Parola konuma bağlıdır (parola|konum): bir parça yanlış yere konursa okunamaz.
   Yani mesajın okunması parçaların doğru yerleştirilmesine bağlıdır.
4. Alıcı tarafı:
   - Senaryo 1 (6 parça): alıcı yapbozu kendisi çözer.
   - Senaryo 2 (5 parça): U-Net parçaları yerleştirir (kenar uyumu) ve eksik
     parçayı görsel olarak doldurur; mesaj 5 parça + parite ile okunur.
   Her iki durumda son kontrol AES-GCM doğrulamasıdır: dizilim yanlışsa mesaj çıkmaz.
"""

import itertools
import os
import struct
import sys

import cv2
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # eski projenin klasörü
sys.path.insert(0, KOK)

from h3_aes_capacity import HEADER_LEN, bits_to_bytes, build_payload, bytes_to_bits, \
    decrypt_message, encrypt_message  # noqa: E402
from h4_embed import embed_bits  # noqa: E402
from h5_extract import extract_payload_bits  # noqa: E402

DEMO = os.path.dirname(os.path.abspath(__file__))
SATIR, SUTUN = 2, 3
N = SATIR * SUTUN
VARSAYILAN_GORSEL = os.path.join(DEMO, "palmiye.png")    # kendi fotoğrafım (768x1024)
VARSAYILAN_MESAJ = "Samsun Universitesi YZM209 - yapboz demosu"
VARSAYILAN_PAROLA = "yapboz-6"
PARCA_KLASORU = os.path.join(DEMO, "parcalar")
CIKTI_KLASORU = os.path.join(DEMO, "cikti")
MODEL_KLASORU = os.path.join(DEMO, "modeller")


# ---------------------------------------------------------------------------
# Görüntüyü parçalara bölme / birleştirme
# ---------------------------------------------------------------------------
def kirp(gray):
    """Görüntüyü 2x3 ızgaraya tam bölünecek boyuta kırpar (512x512 -> 512x510)."""
    h, w = gray.shape
    return gray[: h - h % SATIR, : w - w % SUTUN].copy()


def bol(gray):
    """Konum sırasıyla (soldan sağa, yukarıdan aşağı) 6 parça döndürür."""
    h, w = gray.shape
    ph, pw = h // SATIR, w // SUTUN
    return [gray[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw].copy()
            for r in range(SATIR) for c in range(SUTUN)]


def birlestir(parcalar, bos_deger=0):
    """Konum sırasındaki 6 parçayı tek görüntüde birleştirir (None -> boş)."""
    ornek = next(p for p in parcalar if p is not None)
    ph, pw = ornek.shape
    out = np.full((ph * SATIR, pw * SUTUN), bos_deger, np.uint8)
    for k, p in enumerate(parcalar):
        if p is not None:
            r, c = divmod(k, SUTUN)
            out[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] = p
    return out


# ---------------------------------------------------------------------------
# Gömme (gönderici) ve çıkarma (alıcı)
# ---------------------------------------------------------------------------
def _konum_parolasi(parola, k):
    return f"{parola}|parca{k}"


def _xor(parcalar):
    out = bytearray(len(parcalar[0]))
    for p in parcalar:
        for i, b in enumerate(p):
            out[i] ^= b
    return bytes(out)


def veri_parcalari(mesaj: bytes, parola: str):
    """AES paketi -> 5 veri parçası + 1 parite parçası (konum 0..5)."""
    paket = encrypt_message(mesaj, parola)
    veri = struct.pack(">H", len(paket)) + paket
    boy = -(-len(veri) // (N - 1))
    veri = veri.ljust(boy * (N - 1), b"\0")
    parcalar = [veri[i * boy:(i + 1) * boy] for i in range(N - 1)]
    return parcalar + [_xor(parcalar)]


def gom(gray, mesaj: bytes, parola: str, bilgi=False):
    """Görüntüyü 6 parçaya böler ve her parçaya kendi verisini Canny+LSB ile gömer.
    bilgi=True ise her parçanın gömme bilgisi (eşikler, harita, kullanılan bit, mod) de döner."""
    gray = kirp(gray)
    parcalar = bol(gray)
    stego, bilgiler = [], []
    for k, (p, d) in enumerate(zip(parcalar, veri_parcalari(mesaj, parola))):
        bits = bytes_to_bits(build_payload(d))
        s, info = embed_bits(p, bits, _konum_parolasi(parola, k))
        stego.append(s)
        bilgiler.append(info)
    return (gray, stego, bilgiler) if bilgi else (gray, stego)


def parca_oku(parca, parola, k):
    """Konum k'ye konmuş parçadan veri okumayı dener; okunamazsa None."""
    try:
        bits = extract_payload_bits(parca, _konum_parolasi(parola, k))
        return bits_to_bytes(bits)[HEADER_LEN:]
    except Exception:
        return None


def coz(dizilim, parola, onbellek=None):
    """
    dizilim: konum sırasıyla 6 parça (eksik olan None, en fazla 1 tane).
    Başarılıysa mesaj (bytes), değilse None. Son kontrol AES-GCM doğrulamasıdır.
    """
    if sum(p is None for p in dizilim) > 1:
        return None
    okunan = []
    for k, p in enumerate(dizilim):
        if p is None:
            okunan.append(None)
            continue
        anahtar = (id(p), k)
        if onbellek is not None and anahtar in onbellek:
            d = onbellek[anahtar]
        else:
            d = parca_oku(p, parola, k)
            if onbellek is not None:
                onbellek[anahtar] = d
        if d is None:
            return None
        okunan.append(d)
    boylar = {len(d) for d in okunan if d is not None}
    if len(boylar) != 1:
        return None
    if None in okunan:                          # eksik parça: XOR ile geri kazan
        i = okunan.index(None)
        okunan[i] = _xor([d for d in okunan if d is not None])
    veri = b"".join(okunan[: N - 1])
    (uzunluk,) = struct.unpack(">H", veri[:2])
    try:
        return decrypt_message(veri[2:2 + uzunluk], parola)
    except Exception:
        return None


def gorsel_oku(yol=None):
    yol = yol or VARSAYILAN_GORSEL
    img = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Görüntü okunamadı: {yol}")
    return img


def parcalari_yukle(klasor=PARCA_KLASORU):
    dosyalar = sorted(f for f in os.listdir(klasor) if f.startswith("kullanici_") and f.endswith(".png"))
    return [(f, cv2.imread(os.path.join(klasor, f), cv2.IMREAD_GRAYSCALE)) for f in dosyalar]


# ---------------------------------------------------------------------------
# Komşuluk (2x3 ızgara)
# ---------------------------------------------------------------------------
def komsuluklar():
    """(sol/üst konum, sağ/alt konum, yön) üçlüleri. yön: 'y' yatay, 'd' dikey."""
    out = []
    for r in range(SATIR):
        for c in range(SUTUN):
            k = r * SUTUN + c
            if c + 1 < SUTUN:
                out.append((k, k + 1, "y"))
            if r + 1 < SATIR:
                out.append((k, k + SUTUN, "d"))
    return out


def en_iyi_dizilimler(D_y, D_d, n_parca, adet=20):
    """
    U-Net uyumsuzluk matrisleriyle tüm dizilimleri puanlar.
    D_y[i, j]: i'nin sağına j gelirse uyumsuzluk; D_d[i, j]: i'nin altına j gelirse.
    n_parca = 6 ise 720, 5 ise 6 x 120 = 720 dizilim denenir.
    Dönüş: [(ortalama_maliyet, dizilim)] ; dizilim[k] = konum k'deki parça indeksi veya None.
    """
    kenarlar = komsuluklar()
    sonuc = []
    bos_secenekleri = [None] if n_parca == N else list(range(N))
    for bos in bos_secenekleri:
        konumlar = [k for k in range(N) if k != bos]
        for perm in itertools.permutations(range(n_parca)):
            diz = [None] * N
            for k, p in zip(konumlar, perm):
                diz[k] = p
            toplam, say = 0.0, 0
            for a, b, yon in kenarlar:
                if diz[a] is None or diz[b] is None:
                    continue
                toplam += (D_y if yon == "y" else D_d)[diz[a], diz[b]]
                say += 1
            sonuc.append((toplam / say, diz))
    sonuc.sort(key=lambda t: t[0])
    return sonuc[:adet]
