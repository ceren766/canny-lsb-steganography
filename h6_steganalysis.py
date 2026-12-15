"""
H6 (3/3): Derin öznitelik + LBP tabanlı steganaliz dedektörü (K4).

Soru: Gizli veri taşıyan görüntüyü temiz görüntüden ayırt edebilen bir dedektör,
hangi gömme yöntemini ne kadar yakalıyor? Doğruluk %50'ye ne kadar yakınsa yöntem o kadar
"görünmez"dir.

İşlem hattı:
  1. Artık (residual) görüntü: SRM "KV" 5x5 yüksek geçiren filtre -> görüntü içeriği bastırılır,
     LSB gürültüsü öne çıkar.
  2. Öznitelikler
       a) El yapımı: çok ölçekli tekdüze LBP histogramı (P=8,R=1 ve P=16,R=2) +
          kırpılmış artık eş-oluşum (yatay/dikey, T=2) -> 78 boyut
       b) Derin: ImageNet'te önceden eğitilmiş ResNet50'nin global ortalama havuzlama çıkışı
          (artık görüntü girdi) -> 2048 boyut
  3. Sınıflandırıcılar: SVM (RBF) ve Aşırı Öğrenme Makinesi (ELM); dördünün topluluğu (ensemble).
  4. Değerlendirme: Kaynak görüntüye göre gruplanmış 5 katlı çapraz doğrulama (aynı fotoğrafın
     yamaları hem eğitimde hem testte bulunmaz).

Veri: data/yamalar/ altındaki 255 adet 256x256 gri yama (58 kayıpsız görüntülük test setinden:
USC-SIPI misc + Kodak). Her yük oranında tüm yöntemler, önerilen yöntemin kapasitesinin yettiği aynı
yamalarda değerlendirilir (Canny-LSB yalnızca bunların içinden kendi kapasitesinin yettiklerinde).
Çalıştırma: python h6_steganalysis.py  -> sonuclar/h6_steganaliz.csv, .png
(İlk çalıştırmada ResNet50 ağırlıkları ~95 MB indirilir.)
"""

import csv
import glob
import os
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import convolve2d
from skimage.feature import local_binary_pattern
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from baselines import METHODS, capacity_bits

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "sonuclar")
PAYLOADS = [0.02, 0.05, 0.10]
MIN_SAMPLES = 40

KV = np.array([[-1, 2, -2, 2, -1],
               [2, -6, 8, -6, 2],
               [-2, 8, -12, 8, -2],
               [2, -6, 8, -6, 2],
               [-1, 2, -2, 2, -1]], np.float64) / 12.0


def residual(gray):
    return convolve2d(gray.astype(np.float64), KV, mode="valid")


# ------------------------------------------------------------------ öznitelikler
def handcrafted_features(gray):
    r = residual(gray)
    feats = []
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(r, P, R, method="uniform")
        h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
        feats.append(h)
    q = np.clip(np.round(r), -2, 2).astype(int) + 2          # 5 düzey
    for a, b in [(q[:, :-1], q[:, 1:]), (q[:-1, :], q[1:, :])]:
        co = np.bincount((a * 5 + b).ravel(), minlength=25).astype(np.float64)
        feats.append(co / co.sum())
    return np.concatenate(feats)


class DeepFeatures:
    def __init__(self):
        import tensorflow as tf
        self.tf = tf
        self.model = tf.keras.applications.ResNet50(include_top=False, weights="imagenet",
                                                    pooling="avg", input_shape=(252, 252, 3))

    def __call__(self, grays, batch=32):
        x = np.stack([np.clip(residual(g), -8, 8) * 16 + 128 for g in grays]).astype(np.float32)
        x = np.repeat(x[..., None], 3, axis=-1)
        x = self.tf.keras.applications.resnet50.preprocess_input(x)
        return self.model.predict(x, batch_size=batch, verbose=0)


# ------------------------------------------------------------------ sınıflandırıcılar
class ELM:
    """Aşırı Öğrenme Makinesi: rastgele gizli katman + kapalı formda (ridge) çıkış ağırlıkları."""

    def __init__(self, hidden=500, reg=1e-2, seed=0):
        self.hidden, self.reg, self.seed = hidden, reg, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], self.hidden))
        self.b = rng.normal(0, 1, self.hidden)
        H = np.tanh(X @ self.W + self.b)
        t = np.where(y == 1, 1.0, -1.0)
        self.beta = np.linalg.solve(H.T @ H + self.reg * np.eye(self.hidden), H.T @ t)
        return self

    def decision_function(self, X):
        return np.tanh(X @ self.W + self.b) @ self.beta


def make_classifiers():
    return {"SVM": lambda: SVC(C=10, gamma="scale"), "ELM": lambda: ELM()}


def evaluate(F_lbp, F_cnn, y, groups):
    """Gruplu 5 katlı CV. Dönüş: {sınıflandırıcı adı: [kat doğrulukları]}"""
    res = {k: [] for k in ["LBP+SVM", "LBP+ELM", "CNN+SVM", "CNN+ELM", "Topluluk"]}
    for tr, te in GroupKFold(n_splits=5).split(F_lbp, y, groups):
        scores = []
        for fname, F in [("LBP", F_lbp), ("CNN", F_cnn)]:
            sc = StandardScaler().fit(F[tr])
            Xtr, Xte = sc.transform(F[tr]), sc.transform(F[te])
            for cname, make in make_classifiers().items():
                clf = make().fit(Xtr, y[tr])
                d_tr, d_te = clf.decision_function(Xtr), clf.decision_function(Xte)
                res[f"{fname}+{cname}"].append(np.mean((d_te > 0) == (y[te] == 1)))
                scores.append(d_te / (np.std(d_tr) + 1e-9))
        res["Topluluk"].append(np.mean((np.mean(scores, axis=0) > 0) == (y[te] == 1)))
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(BASE, "data", "yamalar", "*.png")))
    covers = [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in files]
    groups_all = np.array([re.sub(r"_\d+_\d+\.png$", "", os.path.basename(f)) for f in files])
    print(f"{len(covers)} yama, {len(set(groups_all))} kaynak görüntü")

    deep = DeepFeatures()
    cov_lbp = np.array([handcrafted_features(g) for g in covers])
    cov_cnn = deep(covers)

    rng = np.random.default_rng(2026)
    rows = []
    for p in PAYLOADS:
        n_bits = int(p * covers[0].size)
        bits = [rng.integers(0, 2, n_bits, dtype=np.uint8) for _ in covers]
        # Adil karşılaştırma: tüm yöntemler, önerilen yöntemin kapasitesinin yettiği AYNI yamalarda
        common = [i for i, g in enumerate(covers) if capacity_bits("Önerilen", g) >= n_bits + 1]
        for mname, fn in METHODS.items():
            keep = [i for i in common if capacity_bits(mname, covers[i]) >= n_bits + 1]
            if len(keep) < MIN_SAMPLES:
                rows.append([p, mname, len(keep)] + ["kapasite yetersiz"] * 5)
                print(f"{p:.2f} bpp | {mname:12s} | n={len(keep)} -> kapasite yetersiz")
                continue
            stegos = [fn(covers[i], bits[i]) for i in keep]
            F_lbp = np.vstack([cov_lbp[keep], np.array([handcrafted_features(s) for s in stegos])])
            F_cnn = np.vstack([cov_cnn[keep], deep(stegos)])
            y = np.r_[np.zeros(len(keep)), np.ones(len(keep))].astype(int)
            g = np.r_[groups_all[keep], groups_all[keep]]
            res = evaluate(F_lbp, F_cnn, y, g)
            cells = [f"{np.mean(v) * 100:.1f} ± {np.std(v) * 100:.1f}" for v in res.values()]
            rows.append([p, mname, len(keep)] + cells)
            print(f"{p:.2f} bpp | {mname:12s} | n={len(keep)} | " +
                  " | ".join(f"{k} %{c}" for k, c in zip(res, cells)))

    header = ["yük (bpp)", "yöntem", "yama sayısı", "LBP+SVM (%)", "LBP+ELM (%)", "CNN+SVM (%)",
              "CNN+ELM (%)", "Topluluk (%)"]
    with open(os.path.join(OUT, "h6_steganaliz.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    plot(rows)


def plot(rows):
    """En güçlü tekil dedektör (LBP+SVM) ve topluluk doğrulukları."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for ax, col, title in [(axes[0], 3, "LBP + SVM (en güçlü tekil dedektör)"),
                           (axes[1], 7, "Topluluk (LBP/CNN x SVM/ELM)")]:
        for j, mname in enumerate(METHODS):
            vals = []
            for p in PAYLOADS:
                r = [x for x in rows if float(x[0]) == p and x[1] == mname][0]
                vals.append(float(r[col].split(" ")[0]) if "±" in r[col] else np.nan)
            ax.bar(np.arange(len(PAYLOADS)) + (j - 1.5) * 0.2, vals, 0.2, label=mname)
        ax.axhline(50, ls="--", c="gray")
        ax.set_xticks(range(len(PAYLOADS)), [f"{p:.2f} bpp" for p in PAYLOADS])
        ax.set_ylim(40, 90)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("Tespit doğruluğu (%)  [50 = rastgele tahmin]")
    axes[0].legend(ncol=2, fontsize=8, loc="upper left")
    fig.suptitle("Düşük doğruluk = daha zor tespit (boş yer: kapasite yetersiz)", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "h6_steganaliz.png"), dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    import sys
    if "--sadece-grafik" in sys.argv:          # CSV'den grafiği yeniden çiz
        with open(os.path.join(OUT, "h6_steganaliz.csv"), encoding="utf-8") as f:
            plot(list(csv.reader(f))[1:])
    else:
        main()
