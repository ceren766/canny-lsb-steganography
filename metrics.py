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
