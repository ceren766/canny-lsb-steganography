"""
H6: Görüntü işleme işlemlerine (saldırılara) dayanıklılık – uzamsal, DCT, DWT ve hibrit yöntemler.

Her yöntem 58 görüntülük test setinin her görüntüsüne aynı 64 baytlık mesajı gizler. Ardından
stego-görüntüye ders kapsamındaki görüntü işleme işlemleri uygulanır ve mesajın eksiksiz
kurtarılıp kurtarılamadığı ölçülür (AES-GCM doğrulaması tek bit hatasını bile yakaladığı için
"kurtarıldı" = BER 0 demektir).

Hibrit yöntemde ayrıca 'işlenme tespiti' ölçülür: saldırı yokken "Değiştirilmemiş", saldırı varken
"İşlenmiş"/"Ağır işlenmiş" denmesi doğru karardır.

Renkli deney: Kodak'ın 18 renkli görüntüsünde YCbCr'nin Y kanalına DCT gömme; renkli JPEG sonrası kurtarma.
Çalıştırma: python h6_saldirilar.py -> sonuclar/h6_saldirilar.csv, h6_saldirilar.png, h6_renkli.csv
"""

import csv
import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import h4_frekans as F
import h4_hibrit as H
from h4_embed import embed_message as lsb_embed
from h5_extract import extract_message as lsb_extract
from metrics import psnr, ssim

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
PASSWORD = "YZM209-gizli-parola"
MSG = b"YZM209 Sayisal Goruntu Isleme - dayaniklilik testi mesaji (64B)."[:64].ljust(64, b".")


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)


def gamma(img, g):
    lut = np.clip(255 * (np.arange(256) / 255) ** g + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def make_attacks(seed=0):
    rng = np.random.default_rng(seed)

    def noise(img, s):
        return np.clip(img + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)

    def salt_pepper(img, p):
        out = img.copy().ravel()
        idx = rng.choice(out.size, int(p * out.size), replace=False)
        out[idx] = rng.choice([0, 255], idx.size)
        return out.reshape(img.shape)

    def sharpen(img):
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        return cv2.addWeighted(img, 1.5, blur, -0.5, 0)

    def rescale(img):
        h, w = img.shape[:2]
        small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    return {
        "Saldırı yok": lambda x: x,
        "Gauss gürültüsü σ=2": lambda x: noise(x, 2),
        "Tuz-biber %1": lambda x: salt_pepper(x, 0.01),
        "Ortalama filtre 3x3": lambda x: cv2.blur(x, (3, 3)),
        "Gauss bulanıklaştırma σ=0,8": lambda x: cv2.GaussianBlur(x, (0, 0), 0.8),
        "Medyan filtre 3x3": lambda x: cv2.medianBlur(x, 3),
        "Keskinleştirme": sharpen,
        "Histogram eşitleme": lambda x: cv2.equalizeHist(x),
        "Gama 0,9": lambda x: gamma(x, 0.9),
        "Parlaklık +10": lambda x: cv2.add(x, 10),
        "JPEG Q=90": lambda x: jpeg(x, 90),
        "JPEG Q=75": lambda x: jpeg(x, 75),
        "JPEG Q=50": lambda x: jpeg(x, 50),
        "Ölçekleme %50 ve geri": rescale,
    }


def try_read(fn):
    try:
        return fn() == MSG
    except Exception:
        return False


def main():
    os.makedirs(OUT, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(BASE, "data", "test_seti", "*.png")))
    attacks = make_attacks()
    methods = ["Uzamsal (kenar-LSB)", "DCT-QIM", "DWT-QIM", "Hibrit: Katman 1"]
    ok = {(m, a): 0 for m in methods for a in attacks}
    detect = {a: 0 for a in attacks}
    qual = {m: [] for m in methods}
    n = 0
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        try:
            stegos = {
                "Uzamsal (kenar-LSB)": lsb_embed(g, MSG, PASSWORD)[0],
                "DCT-QIM": F.embed_message(g, MSG, PASSWORD, "dct"),
                "DWT-QIM": F.embed_message(g, MSG, PASSWORD, "dwt"),
                "Hibrit: Katman 1": H.embed(g, MSG, b"U" * 1000, PASSWORD)[0],
            }
        except ValueError:
            continue                                   # kapasite yetersiz görüntü
        n += 1
        for m, s in stegos.items():
            qual[m].append((psnr(g, s), ssim(g, s)))
        for a, fn in attacks.items():
            att = {m: fn(s) for m, s in stegos.items()}
            ok[("Uzamsal (kenar-LSB)", a)] += try_read(lambda: lsb_extract(att["Uzamsal (kenar-LSB)"], PASSWORD))
            ok[("DCT-QIM", a)] += try_read(lambda: F.extract_message(att["DCT-QIM"], PASSWORD, "dct"))
            ok[("DWT-QIM", a)] += try_read(lambda: F.extract_message(att["DWT-QIM"], PASSWORD, "dwt"))
            r = H.extract(att["Hibrit: Katman 1"], PASSWORD)
            ok[("Hibrit: Katman 1", a)] += r["katman1"] == MSG
            detect[a] += (r["durum"] == "Değiştirilmemiş") == (a == "Saldırı yok")
    rows = []
    for a in attacks:
        rows.append([a] + [f"{100 * ok[(m, a)] / n:.0f}" for m in methods] + [f"{100 * detect[a] / n:.0f}"])
    header = ["işlem", *[f"{m} kurtarma (%)" for m in methods], "Hibrit işlenme tespiti doğru (%)"]
    with open(os.path.join(OUT, "h6_saldirilar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
        w.writerow([])
        w.writerow(["yöntem", "PSNR ort (dB)", "PSNR min (dB)", "SSIM ort", "SSIM min", "görüntü"])
        for m in methods:
            q = np.array(qual[m])
            w.writerow([m, f"{q[:, 0].mean():.2f}", f"{q[:, 0].min():.2f}", f"{q[:, 1].mean():.4f}",
                        f"{q[:, 1].min():.4f}", n])
    print(f"{n} görüntü")
    print(" | ".join(header))
    for r in rows:
        print(" | ".join(r))
    for m in methods:
        q = np.array(qual[m])
        print(f"{m:22s} PSNR ort {q[:, 0].mean():.2f} min {q[:, 0].min():.2f} | SSIM ort {q[:, 1].mean():.4f} "
              f"min {q[:, 1].min():.4f}")

    # Isı haritası
    mat = np.array([[float(x) for x in r[1:5]] for r in rows])
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(4), ["Uzamsal\nkenar-LSB", "DCT-QIM", "DWT-QIM", "Hibrit\nKatman 1"])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"Mesajın eksiksiz kurtarıldığı görüntü oranı (%), {n} görüntü")
    fig.colorbar(im, ax=ax, fraction=0.03)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "h6_saldirilar.png"), dpi=130, bbox_inches="tight")
    plt.close()
    color_experiment()


def color_experiment():
    """Renkli görüntüler: YCbCr Y kanalına DCT-QIM; renkli JPEG sonrası kurtarma."""
    rows = []
    for p in sorted(glob.glob(os.path.join(BASE, "data", "renkli", "*.png"))):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        s = F.embed_message(img, MSG, PASSWORD, "dct")
        res = [try_read(lambda: F.extract_message(x, PASSWORD, "dct")) for x in [s, jpeg(s, 90), jpeg(s, 75)]]
        rows.append([os.path.basename(p)[:-4], f"{psnr(img, s):.2f}", *["Evet" if r else "Hayır" for r in res]])
    with open(os.path.join(OUT, "h6_renkli.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["görüntü", "PSNR (RGB, dB)", "kayıpsız", "JPEG Q=90", "JPEG Q=75"])
        w.writerows(rows)
    ps = np.array([float(r[1]) for r in rows])
    print(f"Renkli ({len(rows)} Kodak): PSNR ort {ps.mean():.2f} min {ps.min():.2f}; kurtarma kayıpsız "
          f"{sum(r[2] == 'Evet' for r in rows)}/{len(rows)}, Q90 {sum(r[3] == 'Evet' for r in rows)}/{len(rows)}, "
          f"Q75 {sum(r[4] == 'Evet' for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
