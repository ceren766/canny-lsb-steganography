"""
H6: Frekans alanı analizi – hangi DCT katsayılarına gömmeli?

  1) 8x8 DCT katsayı enerjisi haritası (Lena, tüm bloklar ortalaması) ve JPEG Q=75 niceleme adımları
     üzerinde seçilen katsayılar.
  2) Aynı Δ=16 ile iki bant karşılaştırması: düşük-orta (0,1),(1,0),(1,1),(0,2),(2,0) ve
     orta (1,2),(2,1),(2,2),(3,1). Ölçüt: PSNR ve JPEG sonrası mesaj kurtarma.
  3) Stego - orijinal fark görüntüsünün FFT genlik spektrumu: uzamsal LSB ve DCT-QIM.
Çalıştırma: python h6_frekans_analizi.py -> sonuclar/frekans_*.png, frekans_bant.csv
"""

import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import h4_frekans as F
from h4_embed import embed_message as lsb_embed
from metrics import psnr

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
PASSWORD = "YZM209-gizli-parola"
MSG = b"Frekans bandi karsilastirma mesaji." * 2
JPEG_Q50 = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
                     [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                     [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                     [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]])


def load(n):
    return cv2.imread(os.path.join(BASE, "data", "standart", n + ".png"), cv2.IMREAD_GRAYSCALE)


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)


def main():
    os.makedirs(OUT, exist_ok=True)
    lena = load("lena")
    energy = np.log10(np.mean(np.abs(F.block_dct(lena.astype(np.float64))), axis=(0, 1)) + 1e-3)
    q75 = np.floor((JPEG_Q50 * 50 + 50) / 100).clip(1)            # libjpeg ölçeklemesi (Q=75)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a, mat, title, cmap in [(ax[0], energy, "Ortalama |DCT| (log10), Lena", "viridis"),
                                (ax[1], q75, "JPEG Q=75 niceleme adımı", "magma_r")]:
        a.imshow(mat, cmap=cmap)
        for i in range(8):
            for j in range(8):
                a.text(j, i, f"{mat[i, j]:.1f}" if mat is energy else f"{mat[i, j]:.0f}",
                       ha="center", va="center", fontsize=7, color="white" if mat is energy else "black")
        for (i, j) in F.DCT_COEFFS:
            a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=2.5))
        for (i, j) in F.DCT_COEFFS_ORTA:
            a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="cyan", lw=2, ls="--"))
        a.set_title(title); a.set_xlabel("yatay frekans (v)"); a.set_ylabel("dikey frekans (u)")
    fig.suptitle("Kırmızı: seçilen düşük-orta bant, kesikli mavi: orta bant", y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "frekans_dct_secimi.png"), dpi=130, bbox_inches="tight")
    plt.close()

    rows = []
    default = list(F.DCT_COEFFS)
    for band_name, band in [("düşük-orta", default), ("orta", F.DCT_COEFFS_ORTA)]:
        F.DCT_COEFFS = band
        for n in ["lena", "baboon", "peppers"]:
            g = load(n)
            s = F.embed_message(g, MSG, PASSWORD, "dct")
            rec = []
            for q in [90, 75, 60, 50]:
                try:
                    rec.append("Evet" if F.extract_message(jpeg(s, q), PASSWORD, "dct") == MSG else "Hayır")
                except Exception:
                    rec.append("Hayır")
            rows.append([band_name, n, f"{psnr(g, s):.2f}", *rec])
    F.DCT_COEFFS = default
    with open(os.path.join(OUT, "frekans_bant.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bant", "görüntü", "PSNR (dB)", "JPEG 90", "JPEG 75", "JPEG 60", "JPEG 50"])
        w.writerows(rows)
    for r in rows:
        print(" | ".join(r))

    s_lsb = lsb_embed(lena, MSG * 20, PASSWORD)[0]
    s_dct = F.embed_message(lena, MSG, PASSWORD, "dct")
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    for k, (name, s) in enumerate([("Uzamsal kenar-LSB", s_lsb), ("DCT-QIM", s_dct)]):
        d = s.astype(np.float64) - lena
        ax[2 * k].imshow(np.abs(d) * (80 if k == 0 else 20), cmap="gray", vmin=0, vmax=255)
        ax[2 * k].set_title(f"{name}: |fark| x{80 if k == 0 else 20}")
        ax[2 * k + 1].imshow(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(d)))), cmap="magma")
        ax[2 * k + 1].set_title(f"{name}: fark FFT genliği (log)")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "frekans_fft_fark.png"), dpi=110, bbox_inches="tight")
    print("sonuclar/frekans_dct_secimi.png, frekans_fft_fark.png")


if __name__ == "__main__":
    main()
