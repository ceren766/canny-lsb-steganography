"""Kalite ve istatistiksel ölçütler: PSNR, SSIM, χ² testleri."""

import numpy as np
from scipy.stats import chi2, chi2_contingency
from skimage.metrics import structural_similarity


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    return structural_similarity(a, b, data_range=255)


def chi2_homogeneity_p(cover, stego):
    """
    H6 ölçütü: orijinal ve stego histogramlarının aynı dağılımdan geldiği sıfır
    hipotezi için χ² homojenlik testi. p > 0,05 -> histogramlar arasında anlamlı fark yok.
    """
    h1 = np.bincount(cover.ravel(), minlength=256)
    h2 = np.bincount(stego.ravel(), minlength=256)
    keep = (h1 + h2) > 0
    return float(chi2_contingency(np.vstack([h1[keep], h2[keep]]))[1])


def westfeld_chi2(img):
    """
    Westfeld & Pfitzmann (2000) χ² saldırısı: Değer çiftleri (2k, 2k+1) histogramlarının
    eşitlenip eşitlenmediğine bakar. Dönen değer gömme olasılığıdır (1'e yakın = LSB gömme şüphesi).
    """
    h = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    even, odd = h[0::2], h[1::2]
    exp = (even + odd) / 2
    keep = exp > 4
    if keep.sum() < 2:
        return 0.0
    stat = np.sum((even[keep] - exp[keep]) ** 2 / exp[keep])
    return float(1 - chi2.cdf(stat, keep.sum() - 1))


# ---------------------------------------------------------------------------
# RS steganaliz (Fridrich, Goljan, Du 2001): LSB değiştirme oranını tahmin eder.
# ---------------------------------------------------------------------------
def _rs_counts(img, mask):
    x = img.astype(np.int32)
    w = x.shape[1] - x.shape[1] % 4
    g = x[:, :w].reshape(-1, 4)
    f = lambda a: np.abs(np.diff(a, axis=1)).sum(axis=1)

    def flip(a, m):
        a = a.copy()
        pos, neg = m == 1, m == -1
        a[:, pos] = a[:, pos] ^ 1                       # F1: 0<->1, 2<->3, ...
        a[:, neg] = ((a[:, neg] + 1) ^ 1) - 1           # F-1: -1<->0, 1<->2, ...
        return a

    f0 = f(g)
    fm = f(flip(g, mask))
    fn = f(flip(g, -mask))
    n = len(g)
    return (np.sum(fm > f0) / n, np.sum(fm < f0) / n, np.sum(fn > f0) / n, np.sum(fn < f0) / n)


def rs_estimate(img):
    """Tahmini gömme oranı (bit/piksel, LSB değiştirme için). Temiz görüntüde ~0."""
    mask = np.array([0, 1, 1, 0])
    est = []
    for a in (img, img.T):                               # yatay ve dikey gruplar
        rm, sm, rn, sn = _rs_counts(a, mask)
        rm1, sm1, rn1, sn1 = _rs_counts(a ^ 1, mask)
        d0, d1, dn0, dn1 = rm - sm, rm1 - sm1, rn - sn, rn1 - sn1
        A, B, C = 2 * (d1 + d0), (dn0 - dn1 - d1 - 3 * d0), d0 - dn0
        if abs(A) < 1e-12:
            x = -C / B if B else 0.0
        else:
            disc = max(B * B - 4 * A * C, 0.0)
            roots = [(-B + s * np.sqrt(disc)) / (2 * A) for s in (1, -1)]
            x = min(roots, key=abs)
        est.append(x / (x - 0.5) if x != 0.5 else 1.0)
    return float(np.mean(est))
