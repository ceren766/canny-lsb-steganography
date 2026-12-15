"""
Final raporundaki 'Kanıtlar / Ekler' görselini üretir (önce h6_rs_analysis.py çalıştırılmalı).
Çalıştırma: python rapor_gorseli.py -> sonuclar/rapor_kanit_gorseli.png
"""

import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h4_embed import build_embedding_map, embed_message, max_plaintext_bytes
from metrics import psnr

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
PASSWORD = "YZM209-gizli-parola"


def main():
    cover = cv2.imread(os.path.join(BASE, "data", "standart", "lena.png"), cv2.IMREAD_GRAYSCALE)
    flat, bitpos, info = build_embedding_map(cover, PASSWORD, mode=2)
    hmap = np.zeros(cover.size, np.uint8)
    hmap[flat[bitpos == 0]] = 120
    hmap[flat[bitpos == 1]] = 255
    stego, _ = embed_message(cover, os.urandom(max_plaintext_bytes(cover, PASSWORD)), PASSWORD)
    diff = np.abs(cover.astype(int) - stego.astype(int))

    with open(os.path.join(OUT, "h6_rs_analizi.csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    methods = ["Sıralı LSB", "Rastgele LSB", "Canny-LSB", "Önerilen"]
    payloads = sorted({float(r[0]) for r in rows})

    fig = plt.figure(figsize=(14, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6])
    a0, a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    a0.imshow(hmap.reshape(cover.shape), cmap="gray"); a0.axis("off")
    a0.set_title(f"1. Gömme haritası (Lena)\ngri: 1 bit, beyaz: 2 bit; {info['kapasite_bpp']:.3f} bpp")
    a1.imshow(diff.reshape(cover.shape) * 80, cmap="gray", vmin=0, vmax=255); a1.axis("off")
    a1.set_title(f"2. |Orijinal - Stego| x80, tam kapasite\nPSNR {psnr(cover, stego):.2f} dB")
    for j, m in enumerate(methods):
        vals = []
        for p in payloads:
            r = [x for x in rows if float(x[0]) == p and x[1] == m][0]
            vals.append(float(r[5]) if r[5] else np.nan)
        a2.bar(np.arange(len(payloads)) + (j - 1.5) * 0.2, vals, 0.2, label=m)
    a2.axhline(0.5, ls="--", c="gray")
    a2.set_xticks(range(len(payloads)), [f"{p:.2f} bpp" for p in payloads])
    a2.set_ylim(0.4, 0.95); a2.grid(axis="y", alpha=.3)
    a2.set_ylabel("RS analizi AUC (0,5 = tespit edilemez)")
    a2.set_title("3. RS steganalizi, 58 kayıpsız görüntü (düşük = zor tespit)")
    a2.legend(ncol=2, fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "rapor_kanit_gorseli.png"), dpi=200, bbox_inches="tight")
    print("sonuclar/rapor_kanit_gorseli.png")


if __name__ == "__main__":
    main()
