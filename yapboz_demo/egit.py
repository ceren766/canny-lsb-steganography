"""
U-Net modellerini eğitir (CPU, kendi kendine denetimli: etiket gerekmez).

  python yapboz_demo/egit.py            # iki modeli de eğitir
  python yapboz_demo/egit.py --hizli    # daha kısa eğitim (deneme için)

Eğitim verisi: data/test_seti'deki 58 kayıpsız görüntünün hepsi (Lena, Peppers, Baboon dahil).
Demo görüntüsü (palmiye.png, kendi fotoğrafım) eğitimde YOKTUR; test onunla yapılır.

KenarNet kaybı : boş bölgede L1.
DoldurNet kaybı: L1 + kenar (Sobel gradyan) kaybı + algısal kayıp + doku (Gram) kaybı.
  Algısal/doku kaybı için önceden eğitilmiş KenarNet'in kodlayıcısı donmuş öznitelik
  çıkarıcı olarak kullanılır (internetten hazır ağ indirmeye gerek yok).
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ortak  # noqa: E402
import unet_model as U  # noqa: E402

HARIC = ("palmiye",)


def egitim_gorselleri():
    klasor = os.path.join(ortak.KOK, "data", "test_seti")
    out = []
    for f in sorted(os.listdir(klasor)):
        if f.endswith(".png") and not any(h in f for h in HARIC):
            g = cv2.imread(os.path.join(klasor, f), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                out.append(g)
    return out


def _rastgele_cevir(a, rng):
    a = np.rot90(a, rng.integers(4))
    return np.ascontiguousarray(a[:, ::-1] if rng.random() < 0.5 else a)


def kenar_batch(imgs, rng, B=64):
    H, W = U.KENAR_H, U.KENAR_BAGLAM + U.KENAR_TAHMIN
    x = np.zeros((B, 2, H, W), np.float32)
    y = np.zeros((B, 1, H, W), np.float32)
    for b in range(B):
        g = _rastgele_cevir(imgs[rng.integers(len(imgs))], rng)
        r, c = rng.integers(g.shape[0] - H), rng.integers(g.shape[1] - W)
        p = g[r:r + H, c:c + W].astype(np.float32) / 255
        y[b, 0] = p
        x[b, 0, :, :U.KENAR_BAGLAM] = p[:, :U.KENAR_BAGLAM]
        x[b, 1, :, U.KENAR_BAGLAM:] = 1
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(x[:, 1:2])


def doldur_batch(imgs, rng, B=16):
    H, W = U.DOLDUR_H, U.DOLDUR_W
    x = np.zeros((B, 2, H, W), np.float32)
    y = np.zeros((B, 1, H, W), np.float32)
    for b in range(B):
        g = _rastgele_cevir(imgs[rng.integers(len(imgs))], rng)
        h, w = g.shape
        sh = int(min(h, w * H / W) * rng.uniform(0.5, 1.0))     # 4:3 (dikey) kırpma
        sw = int(sh * W / H)
        r, c = rng.integers(h - sh + 1), rng.integers(w - sw + 1)
        p = cv2.resize(g[r:r + sh, c:c + sw], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        m = U.izgara_maskesi(H, W, rng.integers(6))
        y[b, 0] = p
        x[b, 0], x[b, 1] = p * (1 - m), m
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(x[:, 1:2])


_SOBEL = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32)


def _grad(t):
    return F.conv2d(t, _SOBEL, padding=1), F.conv2d(t, _SOBEL.transpose(2, 3), padding=1)


def kenar_kaybi(tahmin, y, m):
    return (F.l1_loss(tahmin, y, reduction="none") * (0.2 + m)).mean()


def doldur_kaybi_olustur(kenar_model):
    kenar_model.eval()
    for p in kenar_model.parameters():
        p.requires_grad_(False)

    olcek = {}

    def kayip(tahmin, y, m):
        birlesik = tahmin * m + y * (1 - m)          # yalnızca boş hücre tahmin edilir
        l1 = (F.l1_loss(tahmin, y, reduction="none") * (0.2 + m)).mean()
        (gx1, gy1), (gx2, gy2) = _grad(birlesik), _grad(y)
        gr = ((gx1 - gx2).abs() + (gy1 - gy2).abs()).mul(m).mean()
        f1, f2 = U.ozellikler(kenar_model, birlesik), U.ozellikler(kenar_model, y)
        alg = sum(F.l1_loss(a, b) for a, b in zip(f1, f2))
        doku = sum(F.l1_loss(U.gram(a), U.gram(b)) for a, b in zip(f1, f2))
        if not olcek:   # ilk adımda her terim L1'in ~%30'u olacak şekilde ölçeklenir
            olcek.update({k: 0.3 * l1.item() / max(v.item(), 1e-12) for k, v in
                          (("gr", gr), ("alg", alg), ("doku", doku))})
            print("kayıp ağırlıkları:", {k: round(v, 3) for k, v in olcek.items()}, flush=True)
        toplam = l1 + olcek["gr"] * gr + olcek["alg"] * alg + olcek["doku"] * doku
        return toplam, {"l1": l1.item(), "gr": gr.item(),
                                                          "alg": alg.item(), "doku": doku.item()}
    return kayip


def egit(ad, model, batch_fn, adim, imgs, yol, kayip_fn=None):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=adim)
    model.train()
    t0 = time.time()
    ort = 0.0
    for i in range(1, adim + 1):
        x, y, m = batch_fn(imgs, rng)
        tahmin = model(x)
        if kayip_fn is None:
            kayip, parcalar = kenar_kaybi(tahmin, y, m), None
        else:
            kayip, parcalar = kayip_fn(tahmin, y, m)
        opt.zero_grad()
        kayip.backward()
        opt.step()
        sch.step()
        ort = 0.98 * ort + 0.02 * kayip.item() if i > 1 else kayip.item()
        if i % 100 == 0 or i == adim:
            ek = "  " + " ".join(f"{k}={v:.4f}" for k, v in parcalar.items()) if parcalar else ""
            print(f"[{ad}] adım {i}/{adim}  kayıp {ort:.4f}{ek}  ({time.time() - t0:.0f} sn)", flush=True)
    model.eval()
    torch.save(model.state_dict(), yol)
    print(f"[{ad}] kaydedildi -> {yol}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hizli", action="store_true")
    ap.add_argument("--sadece", choices=["kenar", "doldur"])
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    imgs = egitim_gorselleri()
    print(f"{len(imgs)} eğitim görüntüsü")
    os.makedirs(ortak.MODEL_KLASORU, exist_ok=True)
    k_yol, d_yol = U.model_yollari(ortak.MODEL_KLASORU)
    carpan = 0.25 if a.hizli else 1.0
    if a.sadece in (None, "kenar"):
        egit("KenarNet", U.kenar_modeli(), kenar_batch, int(1500 * carpan), imgs, k_yol)
    if a.sadece in (None, "doldur"):
        kenar = U.yukle(k_yol, U.kenar_modeli)
        egit("DoldurNet", U.doldur_modeli(), doldur_batch, int(3000 * carpan), imgs, d_yol,
             kayip_fn=doldur_kaybi_olustur(kenar))


if __name__ == "__main__":
    main()
