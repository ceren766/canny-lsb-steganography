"""
H6: RS steganaliz (Fridrich vd. 2001) ile 58 görüntülük kayıpsız test setinde karşılaştırma.

RS analizi, LSB değiştirme yöntemlerine karşı en bilinen yapısal saldırılardan biridir:
görüntüdeki "düzenli" (R) ve "tekil" (S) piksel gruplarının LSB çevirmeye tepkisinden
gömme oranını tahmin eder. Her yöntem için:
  - ortalama tahmin artışı  = RS(stego) - RS(orijinal)   (0'a yakın = iz yok)
  - AUC                     = RS tahmini ile temiz/stego ayırma başarısı (0,5 = tespit edilemez)
Her yük oranında tüm yöntemler, önerilen yöntemin kapasitesinin yettiği AYNI görüntülerde ölçülür.
Çalıştırma: python h6_rs_analysis.py -> sonuclar/h6_rs_analizi.csv, .png
"""

import csv
import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from baselines import METHODS, capacity_bits
from metrics import rs_estimate

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
PAYLOADS = [0.02, 0.05, 0.10]


def main():
    os.makedirs(OUT, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(BASE, "data", "test_seti", "*.png")))
    covers = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths]
    cov_rs = np.array([rs_estimate(c) for c in covers])
    caps = {m: np.array([capacity_bits(m, c) for c in covers]) for m in METHODS}
    rng = np.random.default_rng(2001)
    rows = []
    for p in PAYLOADS:
        need = np.array([int(p * c.size) + 1 for c in covers])
        common = np.flatnonzero(caps["Önerilen"] >= need)
        for m, fn in METHODS.items():
            keep = [i for i in common if caps[m][i] >= need[i]]
            if len(keep) < 10:
                rows.append([p, m, len(keep), "kapasite yetersiz", "", ""])
                continue
            st = np.array([rs_estimate(fn(covers[i], rng.integers(0, 2, need[i] - 1, dtype=np.uint8)))
                           for i in keep])
            c = cov_rs[keep]
            auc = roc_auc_score(np.r_[np.zeros(len(c)), np.ones(len(st))], np.r_[c, st])
            rows.append([p, m, len(keep), f"{np.mean(st - c):.4f}", f"{np.median(st - c):.4f}", f"{auc:.3f}"])
            print(f"{p:.2f} bpp | {m:12s} | n={len(keep):2d} | ort. artış {np.mean(st - c):+.4f} | AUC {auc:.3f}")
    header = ["yük (bpp)", "yöntem", "görüntü sayısı", "RS tahmin artışı (ort.)", "RS tahmin artışı (medyan)", "AUC"]
    with open(os.path.join(OUT, "h6_rs_analizi.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for j, m in enumerate(METHODS):
        vals = [float(r[5]) if r[5] else np.nan for r in rows if r[1] == m]
        ax.bar(np.arange(len(PAYLOADS)) + (j - 1.5) * 0.2, vals, 0.2, label=m)
    ax.axhline(0.5, ls="--", c="gray")
    ax.set_xticks(range(len(PAYLOADS)), [f"{p:.2f} bpp" for p in PAYLOADS])
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("RS analizi AUC (0,5 = tespit edilemez)")
    ax.set_title(f"RS steganaliz, {len(covers)} kayıpsız görüntü")
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "h6_rs_analizi.png"), dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
