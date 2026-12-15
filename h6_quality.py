"""
H6 (1/3): Görüntü kalitesi ve istatistiksel görünmezlik.
Standart görüntülerde (USC-SIPI Lena, Baboon, Peppers) dört yöntem aynı yükte karşılaştırılır;
ardından 58 görüntülük test setinde (USC-SIPI misc + Kodak) önerilen yöntem ölçülür.
Ölçütler: PSNR (≥ 45 dB), SSIM (≥ 0,98), χ² homojenlik p (> 0,05), Westfeld χ² gömme olasılığı.
Çalıştırma: python h6_quality.py  -> sonuclar/h6_kalite.csv, sonuclar/h6_kalite_test_seti.csv
"""

import csv
import os

import cv2
import numpy as np

from baselines import METHODS, capacity_bits
from metrics import chi2_homogeneity_p, psnr, ssim, westfeld_chi2

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
IMAGES = ["lena", "baboon", "peppers"]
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
    test_set()


def test_set():
    """58 görüntülük test seti: her görüntüde 0,05 bpp ve tam kapasite."""
    import glob
    rng = np.random.default_rng(58)
    rows = []
    for path in sorted(glob.glob(os.path.join(BASE, "data", "test_seti", "*.png"))):
        cover = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        cap = capacity_bits("Önerilen", cover)
        row = [os.path.basename(path)[:-4], f"{cover.shape[1]}x{cover.shape[0]}", f"{cap / cover.size:.4f}"]
        for n in [int(0.05 * cover.size), cap]:
            bits = rng.integers(0, 2, n, dtype=np.uint8)
            stego = METHODS["Önerilen"](cover, bits)
            if stego is None:
                row += ["kapasite yetersiz", "", ""]
            else:
                row += [f"{psnr(cover, stego):.2f}", f"{ssim(cover, stego):.5f}",
                        f"{chi2_homogeneity_p(cover, stego):.4f}"]
        rows.append(row)
    header = ["görüntü", "boyut", "kapasite (bpp)", "PSNR 0,05", "SSIM 0,05", "χ² p 0,05",
              "PSNR tam", "SSIM tam", "χ² p tam"]
    with open(os.path.join(OUT, "h6_kalite_test_seti.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    cap = np.array([float(r[2]) for r in rows])
    ok05 = [r for r in rows if r[3] != "kapasite yetersiz"]
    f = lambda col, rs: np.array([float(r[col]) for r in rs])
    print("=" * 70)
    print(f"Test seti: {len(rows)} görüntü")
    print(f"Kapasite (bpp): min {cap.min():.3f}, medyan {np.median(cap):.3f}, ort {cap.mean():.3f}, "
          f"maks {cap.max():.3f}; ≥ 0,05 bpp olan: {np.sum(cap >= 0.05)}/{len(rows)}")
    print(f"0,05 bpp ({len(ok05)} görüntü): PSNR min {f(3, ok05).min():.2f} ort {f(3, ok05).mean():.2f} dB, "
          f"SSIM min {f(4, ok05).min():.5f}, χ² p min {f(5, ok05).min():.4f}")
    print(f"Tam kapasite ({len(rows)} görüntü): PSNR min {f(6, rows).min():.2f} ort {f(6, rows).mean():.2f} dB, "
          f"SSIM min {f(7, rows).min():.5f}, χ² p min {f(8, rows).min():.4f}")
    low = [r[0] for r in rows if float(r[2]) < 0.05]
    if low:
        print("0,05 bpp altında kalanlar:", ", ".join(low))


if __name__ == "__main__":
    main()
