"""
H6 (1/3): Görüntü kalitesi ve istatistiksel görünmezlik.
Standart görüntülerde (Lena, Baboon, Fruits) dört yöntem aynı yükte karşılaştırılır.
Ölçütler: PSNR (≥ 45 dB), SSIM (≥ 0,98), χ² homojenlik p (> 0,05), Westfeld χ² gömme olasılığı.
Çalıştırma: python h6_quality.py  -> sonuclar/h6_kalite.csv
"""

import csv
import os

import cv2
import numpy as np

from baselines import METHODS, capacity_bits
from metrics import chi2_homogeneity_p, psnr, ssim, westfeld_chi2

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
IMAGES = ["lena", "baboon", "fruits"]
PAYLOADS = [0.02, 0.05]          # bit / piksel


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows = []
    for name in IMAGES:
        cover = cv2.imread(os.path.join(BASE, "data", "standart", name + ".png"), cv2.IMREAD_GRAYSCALE)
        cases = [(p, int(p * cover.size)) for p in PAYLOADS]
        rows.append([name, "0", "Orijinal (gömme yok)", 0, "", "", "", "", f"{westfeld_chi2(cover):.4f}"])
        cap = capacity_bits("Önerilen", cover)
        cases.append(("tam", cap))
        for label, n in cases:
            bits = rng.integers(0, 2, n, dtype=np.uint8)   # AES çıktısı gibi rastgele bitler
            for mname, fn in METHODS.items():
                if label == "tam" and mname != "Önerilen":
                    continue
                stego = fn(cover, bits)
                if stego is None:
                    rows.append([name, label, mname, n, "kapasite yetersiz", "", "", "", ""])
                    continue
                rows.append([name, label, mname, n, f"{capacity_bits(mname, cover) / cover.size:.4f}",
                             f"{psnr(cover, stego):.2f}", f"{ssim(cover, stego):.5f}",
                             f"{chi2_homogeneity_p(cover, stego):.4f}", f"{westfeld_chi2(stego):.4f}"])
    header = ["görüntü", "yük (bpp)", "yöntem", "bit", "kapasite (bpp)", "PSNR (dB)", "SSIM",
              "χ² homojenlik p", "Westfeld olasılığı"]
    with open(os.path.join(OUT, "h6_kalite.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(" | ".join(header))
    for r in rows:
        print(" | ".join(str(x) for x in r))


if __name__ == "__main__":
    main()
