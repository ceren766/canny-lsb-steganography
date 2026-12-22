"""
Eksik parçaya doku ekleme: U-Net kaba tahmini + doku yamaları (image quilting, Efros ve Freeman 2001).

U-Net eksik hücrenin genel yapısını (aydınlık, büyük şekiller) tahmin eder ama piksel hatasıyla
eğitildiği için bulanıktır. Burada delik, alıcıya ulaşan 5 parçadan kopyalanan P x P yamalarla
satır satır doldurulur. Her yama için:
  1) U-Net tahmininin düşük frekansına benzerlik (4x4 blok ortalamaları),
  2) zaten dolu komşularla örtüşen şeritte uyum,
  3) kaynak yamanın deliğe dikey uzaklığı (gökyüzü üstte, zemin altta kalsın diye)
birlikte puanlanır. Yamalar arasındaki dikiş en az hatalı yoldan (dinamik programlama) kesilir.
Son olarak sonucun düşük frekansı U-Net tahminiyle değiştirilir: genel yapı U-Net'ten, ince doku
gerçek parçalardan gelir. Gizli veri taşımaz; görsel kurtarmadır.
"""

import cv2
import numpy as np
import torch


def _kesim_maskesi(e):
    """e: (P, A) örtüşme hatası. Her satırda en az hatalı dikey kesim; True = yeni yama tarafı."""
    P, A = e.shape
    M = e.copy()
    geri = np.zeros((P, A), int)
    for i in range(1, P):
        for j in range(A):
            lo, hi = max(0, j - 1), min(A, j + 2)
            k = lo + int(np.argmin(M[i - 1, lo:hi]))
            geri[i, j] = k
            M[i, j] += M[i - 1, k]
    maske = np.zeros((P, A), bool)
    j = int(np.argmin(M[-1]))
    for i in range(P - 1, -1, -1):
        maske[i, j:] = True
        j = geri[i, j]
    return maske


def _izgara(a0, n, L, P, A):
    bas, son = max(0, a0 - A), min(L - P, a0 + n - P + A)
    v = list(range(bas, son + 1, P - A))
    if v[-1] != son:
        v.append(son)
    return v


def doku_yamalari(goruntu, r0, c0, h, w, kaba, P=48, A=16, K=400, alfa=1.0, beta=2.0, kaynak_adim=4):
    """goruntu: uint8 tam görüntü (delik içi önemsiz); kaba: delik için U-Net tahmini (h, w) uint8."""
    H, W = goruntu.shape
    tuval = goruntu.astype(np.float32).copy()
    tuval[r0:r0 + h, c0:c0 + w] = kaba
    dolu = np.ones((H, W), bool)
    dolu[r0:r0 + h, c0:c0 + w] = False
    D, B = 4, P // 4

    ys, xs = np.arange(0, H - P + 1, kaynak_adim), np.arange(0, W - P + 1, kaynak_adim)
    YY, XX = (a.ravel() for a in np.meshgrid(ys, xs, indexing="ij"))
    ok = ~((YY + P > r0) & (YY < r0 + h) & (XX + P > c0) & (XX < c0 + w))   # deliğe değmeyenler
    YY, XX = YY[ok], XX[ok]
    g = goruntu.astype(np.float32)
    kaynak = np.stack([g[y:y + P, x:x + P] for y, x in zip(YY, XX)])
    kd = torch.from_numpy(kaynak.reshape(-1, D, B, D, B).mean((2, 4)).reshape(len(kaynak), D * D))

    for y in _izgara(r0, h, H, P, A):
        for x in _izgara(c0, w, W, P, A):
            hedef = tuval[y:y + P, x:x + P]
            bil = dolu[y:y + P, x:x + P]
            dl = torch.cdist(torch.from_numpy(hedef.reshape(D, B, D, B).mean((1, 3)).ravel())[None], kd)[0]
            aday = torch.topk(dl, K, largest=False).indices.numpy()
            puan = alfa * dl[aday].numpy() ** 2 / (D * D) + beta * np.abs(YY[aday] - y)
            if bil.any():
                puan = puan + ((kaynak[aday] - hedef[None]) ** 2 * bil[None]).sum((1, 2)) / bil.sum()
            yama = kaynak[aday[np.argmin(puan)]]
            yeni = np.ones((P, P), bool)
            e = (yama - hedef) ** 2
            if bil[:, :A].all():
                yeni[:, :A] &= _kesim_maskesi(e[:, :A])
            if bil[:A, :].all():
                yeni[:A, :] &= _kesim_maskesi(e[:A, :].T).T
            yy, xx = np.mgrid[y:y + P, x:x + P]
            orj = ~((yy >= r0) & (yy < r0 + h) & (xx >= c0) & (xx < c0 + w))   # alınan pikseller değişmez
            yaz = (yeni | ~bil) & ~orj
            hedef[yaz] = yama[yaz]
            dolu[y:y + P, x:x + P] |= ~orj
    return np.clip(tuval[r0:r0 + h, c0:c0 + w], 0, 255).astype(np.uint8)


def karma_dolgu(goruntu, bos_konum, ph, pw, kaba, sutun=3, sigma=12):
    """Doku yamaları + U-Net'in düşük frekansı. Dönüş: (son parça, yalnız yamalı parça)."""
    r, c = divmod(bos_konum, sutun)
    yamali = doku_yamalari(goruntu, r * ph, c * pw, ph, pw, kaba).astype(np.float32)
    bulanik = lambda a: cv2.GaussianBlur(a, (0, 0), sigma)
    son = yamali - bulanik(yamali) + bulanik(kaba.astype(np.float32))
    return np.clip(son, 0, 255).astype(np.uint8), yamali.astype(np.uint8)
