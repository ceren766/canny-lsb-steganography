"""
H4 + H5 doğrulama testleri ve kanıt görseli.
Çalıştırma: python h45_test.py
"""

import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h3_aes_capacity import CapacityError, build_payload, bytes_to_bits, encrypt_message
from h4_embed import build_embedding_map, embed_bits, embed_message, max_plaintext_bytes
from h5_extract import ber, extract_message, extract_payload_bits

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
PASSWORD = "YZM209-gizli-parola"
IMAGES = ["lena", "baboon", "peppers"]


def load(name):
    return cv2.imread(os.path.join(BASE, "data", "standart", name + ".png"), cv2.IMREAD_GRAYSCALE)


def main():
    os.makedirs(OUT, exist_ok=True)
    message = ("Samsun Universitesi YZM209 - Canny + LSB on-maskeleme + AES-256 "
               "steganografi final testi. ").encode() * 8          # 768 bayt
    rows, all_ok = [], True
    for name in IMAGES:
        cover = load(name)
        bits = bytes_to_bits(build_payload(encrypt_message(message, PASSWORD)))
        stego, info = embed_bits(cover, bits, PASSWORD)
        # 1) Senkronizasyon: gönderici ve alıcı haritası aynı mı?
        f1, b1, _ = build_embedding_map(cover, PASSWORD)
        f2, b2, _ = build_embedding_map(stego, PASSWORD)
        sync = np.array_equal(f1, f2) and np.array_equal(b1, b2)
        # 2) Tam tur + BER
        recovered = extract_message(stego, PASSWORD)
        # BER: gömülen bitler ile alıcının okuduğu bitler
        b_err = ber(bits, extract_payload_bits(stego, PASSWORD))
        ok_round = recovered == message
        # 3) Yanlış parola
        try:
            extract_message(stego, "yanlis-parola")
            ok_wrong = False
        except ValueError:
            ok_wrong = True
        # 4) Kapasite aşımı
        try:
            embed_message(cover, b"A" * (max_plaintext_bytes(cover, PASSWORD) + 1), PASSWORD)
            ok_cap = False
        except CapacityError:
            ok_cap = True
        # 5) Sınırdaki en uzun mesaj
        full = b"B" * max_plaintext_bytes(cover, PASSWORD)
        s_full, info_full = embed_message(cover, full, PASSWORD)
        ok_full = extract_message(s_full, PASSWORD) == full and info_full["mod"] == 2
        ok = sync and ok_round and ok_wrong and ok_cap and ok_full and b_err == 0
        all_ok &= ok
        rows.append((name, info, sync, ok_round, b_err, ok_wrong, ok_cap, ok_full))

    # Test seti: 58 görüntünün her birinde, kapasiteye sığan en uzun mesajın %50'si
    import glob
    paths = sorted(glob.glob(os.path.join(BASE, "data", "test_seti", "*.png")))
    n_ok, ber_sum, wrong_ok = 0, 0.0, 0
    for p in paths:
        cover = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        msg = os.urandom(max(1, max_plaintext_bytes(cover, PASSWORD) // 2))
        bits = bytes_to_bits(build_payload(encrypt_message(msg, PASSWORD)))
        stego, _ = embed_bits(cover, bits, PASSWORD)
        b_err = ber(bits, extract_payload_bits(stego, PASSWORD))
        ber_sum += b_err
        n_ok += extract_message(stego, PASSWORD) == msg and b_err == 0
        try:
            extract_message(stego, "yanlis-parola")
        except ValueError:
            wrong_ok += 1
    all_ok &= n_ok == len(paths) and wrong_ok == len(paths)

    yes = lambda b: "BAŞARILI" if b else "BAŞARISIZ"
    print("-" * 100)
    print(f"Mesaj: {len(message)} bayt düz metin (+48 bayt AES/başlık ek yükü)")
    for name, info, sync, r, b, w, c, f in rows:
        print(f"{name:7s} kapasite={info['kapasite_bit']:6d} bit ({info['kapasite_bpp']:.4f} bpp), "
              f"2-bit piksel={info['iki_bitlik_piksel']}, eşik={info['esikler']}, mesaj modu={info['mod']}")
        print(f"        senkron harita: {yes(sync)} | tam tur: {yes(r)} | BER={b:.4f} | "
              f"yanlış parola reddi: {yes(w)} | kapasite aşımı: {yes(c)} | tam kapasite (mod 2): {yes(f)}")
    print(f"Test seti ({len(paths)} görüntü, kapasitenin %50'si): tam tur {n_ok}/{len(paths)}, "
          f"ortalama BER={ber_sum / len(paths):.4f}, yanlış parola reddi {wrong_ok}/{len(paths)}")
    print("-" * 100)

    # Kanıt görseli (Lena)
    cover = load("lena")
    stego, info = embed_message(cover, message, PASSWORD)
    flat, bitpos, _ = build_embedding_map(cover, PASSWORD, mode=2)
    uflat, _, _ = build_embedding_map(cover, PASSWORD, mode=info["mod"])
    used = np.zeros(cover.size, np.uint8)
    used[uflat[:info["kullanilan_bit"]]] = 255
    hmap = np.zeros(cover.size, np.uint8)
    hmap[flat[bitpos == 0]] = 120   # 1 bitlik (ve 2 bitlik piksellerin bit-0'ı)
    hmap[flat[bitpos == 1]] = 255   # 2 bitlik pikseller
    diff = np.abs(cover.astype(int) - stego.astype(int))
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.8))
    ax[0].imshow(cover, cmap="gray"); ax[0].set_title("1. Orijinal (Lena)")
    ax[1].imshow(hmap.reshape(cover.shape), cmap="gray")
    ax[1].set_title(f"2. Gömme haritası\n(gri: 1 bit, beyaz: 2 bit; {info['kapasite_bpp']:.3f} bpp)")
    ax[2].imshow(used.reshape(cover.shape), cmap="gray")
    ax[2].set_title(f"3. Kullanılan pikseller (mod {info['mod']})\n({len(message)} bayt, parolaya bağlı sıra)")
    ax[3].imshow(diff * 80, cmap="gray", vmin=0, vmax=255)
    ax[3].set_title("4. |Orijinal - Stego| x80")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "h45_kanit_gorseli.png"), dpi=150, bbox_inches="tight")
    print("Kanıt görseli: sonuclar/h45_kanit_gorseli.png")
    return all_ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
