"""
H6 (2/3): Sayısal görüntü işleme analiz paketi.
  A) Kenar dedektörü karşılaştırması: Sobel, Prewitt, LoG, Canny (kapasite ve LSB'ye duyarlılık)
  B) Morfolojik genişletme çekirdeği - kapasite - PSNR ilişkisi
  C) Histogram, bit düzlemleri, fark görüntüsü ve FFT genlik spektrumu
  D) Gürültü / filtre / JPEG saldırıları sonrası bit hata oranı (BER)
Çalıştırma: python h6_dip_analysis.py  -> sonuclar/dip_*.png ve dip_*.csv
"""

import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h2_canny_mask import edge_iou, get_adaptive_canny_mask, get_plain_canny_mask
from h3_aes_capacity import build_payload, bytes_to_bits, encrypt_message
from h4_embed import build_embedding_map, embed_bits, embed_message, max_plaintext_bytes
from h5_extract import ber, extract_message, extract_payload_bits
from metrics import psnr

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
PASSWORD = "YZM209-gizli-parola"
IMAGES = ["lena", "baboon", "peppers"]


def load(name):
    return cv2.imread(os.path.join(BASE, "data", "standart", name + ".png"), cv2.IMREAD_GRAYSCALE)


def save_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- A) Kenar dedektörleri
def _otsu_on_magnitude(mag):
    m = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, t = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return t


def edge_map(gray, method):
    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float64)
    if method == "Sobel":
        return _otsu_on_magnitude(np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1)))
    if method == "Prewitt":
        kx = np.array([[-1, 0, 1]] * 3, np.float64)
        return _otsu_on_magnitude(np.hypot(cv2.filter2D(g, -1, kx), cv2.filter2D(g, -1, kx.T)))
    if method == "LoG":
        return _otsu_on_magnitude(np.abs(cv2.Laplacian(g, cv2.CV_64F, ksize=3)))
    if method == "Canny":                                # medyan tabanlı eşikler, 0xFE maskesi YOK
        return get_plain_canny_mask(gray, get_adaptive_canny_mask(gray)[1])
    raise ValueError(method)


def part_a():
    rng = np.random.default_rng(42)
    rows, maps = [], {}
    for name in IMAGES:
        gray = load(name)
        stego = (gray & 0xFE) | rng.integers(0, 2, gray.shape, dtype=np.uint8)
        for m in ["Sobel", "Prewitt", "LoG", "Canny"]:
            e_plain, s_plain = edge_map(gray, m), edge_map(stego, m)
            e_mask, s_mask = edge_map(gray & 0xFE, m), edge_map(stego & 0xFE, m)
            rows.append([name, m, f"{np.count_nonzero(e_mask) / gray.size:.4f}",
                         f"{edge_iou(e_plain, s_plain):.2f}", f"{edge_iou(e_mask, s_mask):.2f}"])
            if name == "lena":
                maps[m] = e_mask
    save_csv("dip_kenar_dedektorleri.csv",
             ["görüntü", "dedektör", "kapasite (bpp)", "IoU ön-maskesiz (%)", "IoU ön-maskeli (%)"], rows)
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for a, (m, e) in zip(ax, maps.items()):
        r = [x for x in rows if x[0] == "lena" and x[1] == m][0]
        a.imshow(e, cmap="gray"); a.axis("off")
        a.set_title(f"{m}: {r[2]} bpp\nIoU maskesiz %{r[3]}, maskeli %{r[4]}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "dip_kenar_dedektorleri.png"), dpi=130, bbox_inches="tight")
    plt.close()
    return rows


# ---------------------------------------------------------------- B) Genişletme
def part_b():
    rows = []
    for name in IMAGES:
        cover = load(name)
        for k in [1, 3, 5, 7]:
            _, _, info = build_embedding_map(cover, PASSWORD, dilate=k)
            n = max_plaintext_bytes(cover, PASSWORD, dilate=k)
            stego, _ = embed_message(cover, b"X" * n, PASSWORD, dilate=k)
            rows.append([name, k, f"{info['kapasite_bpp']:.4f}", n, f"{psnr(cover, stego):.2f}"])
    save_csv("dip_genisletme.csv", ["görüntü", "çekirdek", "kapasite (bpp)", "en uzun mesaj (bayt)",
                                    "PSNR tam kapasite (dB)"], rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in IMAGES:
        r = [x for x in rows if x[0] == name]
        ax[0].plot([x[1] for x in r], [float(x[2]) for x in r], "o-", label=name)
        ax[1].plot([x[1] for x in r], [float(x[4]) for x in r], "o-", label=name)
    ax[0].axhline(0.05, ls="--", c="gray"); ax[0].text(1, 0.06, "H3 hedefi 0,05 bpp", color="gray")
    ax[1].axhline(45, ls="--", c="gray"); ax[1].text(1, 45.5, "H6 hedefi 45 dB", color="gray")
    ax[0].set(xlabel="Genişletme çekirdeği (k x k)", ylabel="Kapasite (bpp)", title="Kapasite")
    ax[1].set(xlabel="Genişletme çekirdeği (k x k)", ylabel="PSNR (dB)", title="Tam kapasitede PSNR")
    for a in ax:
        a.set_xticks([1, 3, 5, 7]); a.legend(); a.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "dip_genisletme.png"), dpi=130, bbox_inches="tight")
    plt.close()
    return rows


# ---------------------------------------------------------------- C) Histogram, bit düzlemi, FFT
def part_c():
    cover = load("lena")
    n = max_plaintext_bytes(cover, PASSWORD)
    stego, _ = embed_message(cover, os.urandom(n), PASSWORD)   # tam kapasite (en kötü durum)
    diff = stego.astype(np.int16) - cover.astype(np.int16)

    fig, ax = plt.subplots(2, 5, figsize=(17, 7))
    for b in range(8):
        a = ax.flat[b]
        a.imshow((stego >> (7 - b)) & 1, cmap="gray"); a.axis("off")
        a.set_title(f"Stego bit düzlemi {7 - b}" + (" (MSB)" if b == 0 else " (LSB)" if b == 7 else ""))
    ax.flat[8].imshow(np.abs(diff) * 80, cmap="gray", vmin=0, vmax=255); ax.flat[8].axis("off")
    ax.flat[8].set_title("|Orijinal - Stego| x80")
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(diff))))
    ax.flat[9].imshow(spec, cmap="magma"); ax.flat[9].axis("off")
    ax.flat[9].set_title("Fark görüntüsü FFT genliği (log)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "dip_bit_duzlemi_fft.png"), dpi=110, bbox_inches="tight")
    plt.close()

    hc = np.bincount(cover.ravel(), minlength=256)
    hs = np.bincount(stego.ravel(), minlength=256)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    ax[0].plot(hc, label="Orijinal"); ax[0].plot(hs, label="Stego", alpha=.7)
    ax[0].set(title="Histogram (Lena, tam kapasite)", xlabel="Gri düzey", ylabel="Piksel sayısı"); ax[0].legend()
    ax[1].bar(np.arange(256), hs - hc, color="tab:red")
    ax[1].set(title="Histogram farkı (Stego - Orijinal)", xlabel="Gri düzey")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "dip_histogram.png"), dpi=130, bbox_inches="tight")
    plt.close()
    return {"degisen_piksel_orani": float(np.mean(diff != 0)), "max_fark": int(np.abs(diff).max()),
            "histogram_L1_fark": int(np.abs(hs - hc).sum())}


# ---------------------------------------------------------------- D) Saldırılar
def _jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def part_d():
    rng = np.random.default_rng(7)
    msg = ("YZM209 saldiri testi. " * 30).encode()
    rows = []
    for name in IMAGES:
        cover = load(name)
        bits = bytes_to_bits(build_payload(encrypt_message(msg, PASSWORD)))
        stego, info = embed_bits(cover, bits, PASSWORD)
        flat, bitpos, _ = build_embedding_map(cover, PASSWORD, mode=info["mod"])
        attacks = {
            "Saldırı yok": stego,
            "Gauss gürültüsü σ=1": np.clip(stego + rng.normal(0, 1, stego.shape), 0, 255).astype(np.uint8),
            "Tuz-biber %0,1": stego.copy(),
            "Medyan 3x3": cv2.medianBlur(stego, 3),
            "JPEG Q=90": _jpeg(stego, 90),
            "JPEG Q=75": _jpeg(stego, 75),
        }
        sp = attacks["Tuz-biber %0,1"].ravel()
        pos = rng.choice(sp.size, int(0.001 * sp.size), replace=False)
        sp[pos] = rng.choice([0, 255], pos.size)
        for aname, img in attacks.items():
            v = img.ravel()
            raw = ((v[flat[:bits.size]] >> bitpos[:bits.size]) & 1)
            b_known = ber(bits, raw)                            # harita biliniyor (en iyi durum)
            f2, _, _ = build_embedding_map(img, PASSWORD, mode=info["mod"])
            sync = np.mean(f2[:bits.size] == flat[:bits.size]) * 100 if f2.size >= bits.size else 0.0
            try:
                ok = extract_message(img, PASSWORD) == msg
            except ValueError:
                ok = False
            rows.append([name, aname, f"{psnr(cover, img):.2f}", f"{b_known:.4f}", f"{sync:.1f}",
                         "Evet" if ok else "Hayır"])
    save_csv("dip_saldirilar.csv", ["görüntü", "saldırı", "PSNR (dB)", "BER (harita bilinirse)",
                                    "aynı kalan yuva (%)", "mesaj çözüldü"], rows)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    for title, fn in [("A) Kenar dedektörleri", part_a), ("B) Genişletme", part_b),
                      ("C) Histogram / bit düzlemi / FFT", part_c), ("D) Saldırılar", part_d)]:
        print("=" * 20, title)
        res = fn()
        if isinstance(res, dict):
            print(res)
        else:
            for r in res:
                print(" | ".join(str(x) for x in r))


if __name__ == "__main__":
    main()
