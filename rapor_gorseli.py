"""
Final raporundaki 'Kanıtlar / Ekler' görselini üretir.
Önce h6_saldirilar.py çalıştırılmalı. Çalıştırma: python rapor_gorseli.py -> sonuclar/rapor_kanit_gorseli.png
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import h4_frekans as F
from h6_frekans_analizi import JPEG_Q50

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")


def main():
    with open(os.path.join(OUT, "h6_saldirilar.csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))
    body = [r for r in rows[1:15] if r]
    n = rows[17][5] if len(rows) > 17 else "?"
    mat = np.array([[float(x) for x in r[1:5]] for r in body])

    fig = plt.figure(figsize=(15, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.3, 1])
    a0, a1 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    a0.imshow(mat.T, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    a0.set_yticks(range(4), ["Uzamsal kenar-LSB", "DCT-QIM", "DWT-QIM", "Hibrit katman 1"])
    short = {"Gauss bulanıklaştırma σ=0,8": "Gauss bulan. σ=0,8", "Ölçekleme %50 ve geri": "Ölçek %50",
             "Histogram eşitleme": "Hist. eşitleme", "Gauss gürültüsü σ=2": "Gauss gür. σ=2"}
    a0.set_xticks(range(len(body)), [short.get(r[0], r[0]) for r in body], rotation=40, ha="right", fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            a0.text(i, j, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=8)
    a0.set_title(f"1. Görüntü işleme işlemlerinden sonra mesaj kurtarma oranı (%), {n} görüntü")

    q75 = np.floor((JPEG_Q50 * 50 + 50) / 100).clip(1)
    a1.imshow(q75, cmap="magma_r")
    for i in range(8):
        for j in range(8):
            a1.text(j, i, f"{q75[i, j]:.0f}", ha="center", va="center", fontsize=7)
    for (i, j) in F.DCT_COEFFS:
        a1.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=2.5))
    a1.set_title("2. JPEG Q=75 niceleme adımları ve\nseçilen DCT katsayıları (kırmızı)")
    a1.set_xticks([]); a1.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "rapor_kanit_gorseli.png"), dpi=200, bbox_inches="tight")
    print("sonuclar/rapor_kanit_gorseli.png")


if __name__ == "__main__":
    main()
