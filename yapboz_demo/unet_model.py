"""
Küçük U-Net modelleri (CPU'da birkaç dakikada eğitilir).

Aynı U-Net mimarisi iki görev için ayrı ayrı eğitilir:
  1. KenarNet  : Bir parçanın sağ kenarındaki 32 sütunu görüp, sağına gelecek
                 komşunun ilk 16 sütununu tahmin eder (kenar devamı tahmini).
                 Tahmin ile aday komşunun gerçek kenarı arasındaki fark,
                 "bu iki parça yan yana mı?" sorusunun uyumsuzluk puanıdır.
                 Dikey komşuluk için parçalar 90 derece döndürülür.
  2. DoldurNet : 2x3 ızgarada bir hücresi boş görüntüyü (128x96'ya küçültülmüş)
                 alıp boş hücreyi doldurur (inpainting). Eksik parça görsel olarak
                 kurtarılır; LSB'deki gizli veri bu yolla geri gelmez, onu parite sağlar.
Girdi: [maskelenmiş görüntü, maske] (2 kanal) -> çıktı: tam görüntü (1 kanal).
"""

import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KENAR_H, KENAR_BAGLAM, KENAR_TAHMIN = 64, 32, 16
DOLDUR_H, DOLDUR_W = 128, 96          # 2x3 ızgara: hücre 64x32 (dikey 3:4 görüntü için)


class _Blok(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                               nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.f(x)


class UNet(nn.Module):
    """Kodlayıcı (aşağı örnekleme) + darboğaz + atlamalı bağlantılı çözücü (yukarı örnekleme)."""

    def __init__(self, taban=16, derinlik=3):
        super().__init__()
        ch = [taban * 2 ** i for i in range(derinlik + 1)]
        self.enc = nn.ModuleList([_Blok(2 if i == 0 else ch[i - 1], ch[i]) for i in range(derinlik)])
        self.dar = _Blok(ch[derinlik - 1], ch[derinlik])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2)
                                 for i in reversed(range(derinlik))])
        self.dec = nn.ModuleList([_Blok(ch[i] * 2, ch[i]) for i in reversed(range(derinlik))])
        self.son = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        atla = []
        for e in self.enc:
            x = e(x)
            atla.append(x)
            x = F.max_pool2d(x, 2)
        x = self.dar(x)
        for u, d in zip(self.up, self.dec):
            x = u(x)
            x = d(torch.cat([x, atla.pop()], 1))
        return torch.sigmoid(self.son(x))


def kenar_modeli():
    return UNet(taban=16, derinlik=3)


def doldur_modeli():
    return UNet(taban=16, derinlik=4)


def yukle(yol, olustur):
    m = olustur()
    m.load_state_dict(torch.load(yol, map_location="cpu"))
    m.eval()
    return m


# ---------------------------------------------------------------------------
# Kenar uyumu (yerleştirme)
# ---------------------------------------------------------------------------
def _kenar_girdisi(sol_serit):
    """sol_serit: (B, H, 32) [0,1] -> (B, 2, H, 48) girdisi."""
    B, H, _ = sol_serit.shape
    x = np.zeros((B, 2, H, KENAR_BAGLAM + KENAR_TAHMIN), np.float32)
    x[:, 0, :, :KENAR_BAGLAM] = sol_serit
    x[:, 1, :, KENAR_BAGLAM:] = 1.0
    return torch.from_numpy(x)


@torch.no_grad()
def _sag_tahmin(model, parcalar):
    """Her parça için sağ kenarın devamı tahmini: (n, H, 16)."""
    H = parcalar[0].shape[0]
    pencere = list(range(0, H - KENAR_H + 1, KENAR_H // 2))
    if pencere[-1] != H - KENAR_H:
        pencere.append(H - KENAR_H)
    out = []
    for p in parcalar:
        serit = p[:, -KENAR_BAGLAM:].astype(np.float32) / 255.0
        batch = np.stack([serit[y:y + KENAR_H] for y in pencere])
        tah = model(_kenar_girdisi(batch))[:, 0, :, KENAR_BAGLAM:].numpy()
        top = np.zeros((H, KENAR_TAHMIN), np.float32)
        say = np.zeros((H, 1), np.float32)
        for y, t in zip(pencere, tah):
            top[y:y + KENAR_H] += t
            say[y:y + KENAR_H] += 1
        out.append(top / say)
    return out


def _yon_matrisi(model, parcalar, k=8):
    """D[i, j]: j, i'nin sağına konursa uyumsuzluk (iki yönlü U-Net tahmini)."""
    n = len(parcalar)
    sag = _sag_tahmin(model, parcalar)                               # i -> sağ komşu tahmini
    sol = _sag_tahmin(model, [np.ascontiguousarray(p[:, ::-1]) for p in parcalar])  # j -> sol komşu (aynalı)
    D = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            gj = parcalar[j][:, :k].astype(np.float32) / 255.0
            gi = parcalar[i][:, -k:][:, ::-1].astype(np.float32) / 255.0
            D[i, j] = 0.5 * (np.abs(sag[i][:, :k] - gj).mean() + np.abs(sol[j][:, :k] - gi).mean())
    return D


def uyumsuzluk_matrisleri(model, parcalar):
    """Yatay (D_y) ve dikey (D_d) uyumsuzluk matrisleri."""
    D_y = _yon_matrisi(model, parcalar)
    # Dikey: 90° saat yönü tersine döndürünce üst kenar sola, alt kenar sağa gelir.
    D_d = _yon_matrisi(model, [np.ascontiguousarray(np.rot90(p)) for p in parcalar])
    return D_y, D_d


def klasik_matrisler(parcalar):
    """Karşılaştırma için U-Net'siz klasik yöntem: sınır piksellerinin mutlak farkı."""
    n = len(parcalar)
    D_y, D_d = np.full((n, n), np.inf), np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                a, b = parcalar[i].astype(np.float32), parcalar[j].astype(np.float32)
                D_y[i, j] = np.abs(a[:, -1] - b[:, 0]).mean()
                D_d[i, j] = np.abs(a[-1, :] - b[0, :]).mean()
    return D_y, D_d


# ---------------------------------------------------------------------------
# Eksik parçayı doldurma
# ---------------------------------------------------------------------------
def izgara_maskesi(h, w, k, satir=2, sutun=3):
    r, c = divmod(k, sutun)
    ys = np.linspace(0, h, satir + 1).round().astype(int)
    xs = np.linspace(0, w, sutun + 1).round().astype(int)
    m = np.zeros((h, w), np.float32)
    m[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] = 1.0
    return m


@torch.no_grad()
def eksigi_doldur(model, birlesik, bos_konum, ph, pw, ara=False):
    """
    birlesik: eksik hücresi boş tam görüntü. Doldurulmuş parça (ph x pw) döndürür.
    ara=True ise adım adım gösterim için ara görüntüler de döner.
    """
    kucuk = cv2.resize(birlesik, (DOLDUR_W, DOLDUR_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    m = izgara_maskesi(DOLDUR_H, DOLDUR_W, bos_konum)
    x = torch.from_numpy(np.stack([kucuk * (1 - m), m])[None])
    tahmin = model(x)[0, 0].numpy()
    tam = cv2.resize(tahmin, (birlesik.shape[1], birlesik.shape[0]), interpolation=cv2.INTER_CUBIC)
    r, c = divmod(bos_konum, 3)
    parca = np.clip(tam[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] * 255, 0, 255).astype(np.uint8)
    if ara:
        return parca, {"girdi": kucuk * (1 - m), "maske": m, "cikti": tahmin}
    return parca


def ozellikler(kenar_model, x):
    """Algısal/doku kaybı için donmuş KenarNet kodlayıcısının ilk iki seviyesi."""
    f1 = kenar_model.enc[0](torch.cat([x, torch.zeros_like(x)], 1))
    f2 = kenar_model.enc[1](F.max_pool2d(f1, 2))
    return [f1, f2]


def gram(f):
    B, C, H, W = f.shape
    f = f.reshape(B, C, H * W)
    return f @ f.transpose(1, 2) / (C * H * W)


def model_yollari(klasor):
    return os.path.join(klasor, "kenar_unet.pt"), os.path.join(klasor, "doldur_unet.pt")
