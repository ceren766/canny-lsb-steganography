"""
SENARYO 2: Bir kullanıcı parçasını göndermeyi unuttu, alıcıda 5 parça var.
U-Net'in her adımı pencerede sırayla gösterilir (pencerede bir tuşa bas ya da tıkla):

  Adım 1  Gelen 5 parça ve boş kalan yuva
  Adım 2  U-Net mimarisi (gerçek modelden çizilir) ve bu girdinin ara katman çıktıları
  Adım 3  KenarNet (U-Net) kenar devamı tahmini: bir parçanın kenarından komşusunu tahmin eder
  Adım 4  Kenar uyum puanları ve en iyi dizilimler (6 boş yuva x 120 sıra = 720 dizilim)
  Adım 5  Parçalar yerine oturur; dizilim AES-GCM ile doğrulanır
  Adım 6  DoldurNet (U-Net) eksik parçanın genel yapısını tahmin eder, doku yamaları 5 parçadan eklenir
  Adım 7  Gizli mesaj (en sonda)

  python yapboz_demo/senaryo2_unet.py                # 6 parçayı gösterir, göndermeyeni tıklayarak seçersiniz
  python yapboz_demo/senaryo2_unet.py --eksik 4      # kullanici_4 göndermedi
  python yapboz_demo/senaryo2_unet.py --otomatik     # pencere açmadan geç, adımları cikti/ klasörüne kaydet

Her adım öne gelen ayrı bir pencerede açılır: üstte açıklama, altta görsel. Bir tuşa bas ya da
tıkla -> sonraki adım. 'f' tam ekran.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

import doku_yama
import ortak
import unet_model as U

TOPLAM = 7
KONUM_ADI = ["sol üst", "orta üst", "sağ üst", "sol alt", "orta alt", "sağ alt"]


class Gosterici:
    """
    Her adım için öne gelen yeni bir pencere açar: üstte adım başlığı ve açıklaması, altında
    o adımın görseli. Bir tuşa basınca ya da tıklayınca pencere kapanır ve sonraki adım açılır.
    'f' tuşu tam ekranı açar/kapatır. Terminale yalnızca kısa kayıt yazılır.
    """

    def __init__(self, otomatik):
        import matplotlib
        if otomatik:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["figure.raise_window"] = True
        self.plt, self.otomatik, self.no = plt, otomatik, 0

    def adim(self, baslik, ciz, aciklama=""):
        self.no += 1
        print(f"Adım {self.no}/{TOPLAM}: {baslik}", flush=True)
        plt = self.plt
        fig = plt.figure(f"Senaryo 2 - Adım {self.no}/{TOPLAM}", figsize=(14, 8.6))
        fig.subplots_adjust(top=0.76, bottom=0.08, left=0.04, right=0.98)
        fig.text(0.5, 0.965, f"Adım {self.no}/{TOPLAM}: {baslik}", ha="center", va="top",
                 fontsize=17, fontweight="bold", color="#1E3A8A")
        if aciklama:
            fig.text(0.5, 0.905, aciklama, ha="center", va="top", fontsize=12, wrap=True)
        ciz(fig)
        if not self.otomatik:
            fig.text(0.5, 0.012, "Devam: bir tuşa bas ya da tıkla   ·   Tam ekran: f", ha="center",
                     va="bottom", fontsize=10, color="gray")
        os.makedirs(ortak.CIKTI_KLASORU, exist_ok=True)
        fig.savefig(os.path.join(ortak.CIKTI_KLASORU, f"2_adim{self.no}.png"), dpi=90)
        if self.otomatik:
            plt.close(fig)
            return

        def kapat(ev):
            if getattr(ev, "key", None) in ("f", "ctrl+f", "cmd+f"):
                return                       # tam ekran tuşu: pencereyi kapatma
            plt.close(fig)
        fig.canvas.mpl_connect("key_press_event", kapat)
        fig.canvas.mpl_connect("button_press_event", kapat)
        try:                                  # pencereyi öne getir (TkAgg/Qt'de; macOS kendisi öne getirir)
            pencere = fig.canvas.manager.window
            if hasattr(pencere, "raise_"):
                pencere.raise_()
            elif hasattr(pencere, "lift"):
                pencere.lift()
                pencere.attributes("-topmost", True)
                pencere.after(300, lambda: pencere.attributes("-topmost", False))
        except Exception:
            pass
        plt.show()                            # pencere kapanana kadar bekler

    def son(self):
        pass


def _goster(ax, img, baslik="", renk="black"):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255 if img.dtype == np.uint8 else 1)
    ax.set_title(baslik, fontsize=9, color=renk)
    ax.set_xticks([]), ax.set_yticks([])


def katman_ciktilari(model, x):
    """Modeli x üzerinde çalıştırır; her bloğun çıktısını (ad, tensör) olarak döndürür (canlı)."""
    kayit = []
    kancalar = []
    D = len(model.enc)
    for i, e in enumerate(model.enc):
        kancalar.append(e.register_forward_hook(lambda m, g, c, i=i: kayit.append((f"kodlayıcı {i + 1}", c))))
    kancalar.append(model.dar.register_forward_hook(lambda m, g, c: kayit.append(("darboğaz", c))))
    for j, d in enumerate(model.dec):
        kancalar.append(d.register_forward_hook(
            lambda m, g, c, j=j: kayit.append((f"çözücü {D - j}", c))))
    with torch.no_grad():
        y = model(x)
    for k in kancalar:
        k.remove()
    return kayit, y


def mimari_ciz(ax, model, kayit, giris_sekli, cikis_sekli):
    """Modelin katmanlarından U şeması çizer: kutular gerçek tensör boyutlarını ve parametreleri gösterir."""
    import matplotlib.patches as mp
    D = len(model.enc)
    boy = {ad: tuple(t.shape[1:]) for ad, t in kayit}
    param = lambda m: sum(p.numel() for p in m.parameters())
    kutular = {}

    SX, SY, BW, BH = 1.45, 1.0, 1.2, 0.78     # yatay/dikey aralık, kutu eni/boyu

    def kutu(ad, x, y, metin, renk):
        x, y = x * SX, y * SY
        ax.add_patch(mp.FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH, boxstyle="round,pad=0.02",
                                       fc=renk, ec="#1E293B", lw=1.2))
        ax.text(x, y, metin, ha="center", va="center", fontsize=8.5, family="monospace")
        kutular[ad] = (x, y)

    def ok(a, b, **kw):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=1.4, **kw))

    sekil = lambda t: "x".join(str(v) for v in t)
    kutu("girdi", -1.1, 0, f"girdi\n{sekil(giris_sekli)}", "#E5E7EB")
    for i in range(D):
        ad = f"kodlayıcı {i + 1}"
        kutu(ad, i, -i, f"{ad}\n{sekil(boy[ad])}\n{param(model.enc[i]):,} p".replace(",", "."), "#BFDBFE")
    kutu("darboğaz", D, -D, f"darboğaz\n{sekil(boy['darboğaz'])}\n{param(model.dar):,} p".replace(",", "."),
         "#FDE68A")
    for j in range(D):
        i = D - 1 - j
        ad = f"çözücü {i + 1}"
        p_ = param(model.dec[j]) + param(model.up[j])
        kutu(ad, 2 * D - i, -i, f"{ad}\n{sekil(boy[ad])}\n{p_:,} p".replace(",", "."), "#BBF7D0")
    kutu("çıktı", 2 * D + 1.1, 0, f"çıktı\n{sekil(cikis_sekli)}", "#E5E7EB")
    g, c_ = kutular["girdi"], kutular["çıktı"]
    ok((g[0] + BW / 2, 0), (kutular["kodlayıcı 1"][0] - BW / 2, 0))
    ok((kutular["çözücü 1"][0] + BW / 2, 0), (c_[0] - BW / 2, 0))
    for i in range(D):
        a = kutular[f"kodlayıcı {i + 1}"]
        b = kutular[f"kodlayıcı {i + 2}"] if i + 1 < D else kutular["darboğaz"]
        ok((a[0] + 0.2, a[1] - BH / 2), (b[0] - 0.2, b[1] + BH / 2), color="#1D4ED8")
        c = kutular[f"çözücü {i + 1}"]
        ust = kutular[f"çözücü {i + 2}"] if i + 1 < D else kutular["darboğaz"]
        ok((ust[0] + 0.2, ust[1] + BH / 2), (c[0] - 0.2, c[1] - BH / 2), color="#15803D")
        ok((a[0] + BW / 2, a[1]), (c[0] - BW / 2, c[1]), color="gray", ls="--")
    ust = kutular["kodlayıcı 1"]
    ax.text(D * SX, ust[1] + 0.08, "atlamalı bağlantılar (kodlayıcı çıktısı çözücüye eklenir)", ha="center",
            va="bottom", fontsize=8, color="gray")
    ax.text(D * SX / 2 - 0.5, -D * SY / 2 - 0.3, "maks. havuzlama\n(yarıya indir)", ha="right", fontsize=8.5,
            color="#1D4ED8")
    ax.text(1.5 * D * SX + 0.5, -D * SY / 2 - 0.3, "ters evrişim\n(2 kat büyüt)", ha="left", fontsize=8.5,
            color="#15803D")
    ax.set_xlim(-1.1 * SX - BW / 2 - 2.2, (2 * D + 1.1) * SX + BW / 2 + 2.2)
    ax.set_ylim(-D * SY - BH / 2 - 0.1, BH / 2 + 0.35)
    ax.set_aspect("equal")
    ax.axis("off")


def eksik_sec(hepsi):
    """6 kullanıcının parçasını gösterir; tıklanan parça 'gönderilmedi' sayılır."""
    import matplotlib.pyplot as plt
    plt.rcParams["figure.raise_window"] = True
    secim = {"k": None}
    fig = plt.figure("Senaryo 2 - Başlangıç", figsize=(14, 7.4))
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.03, right=0.97, wspace=0.08)
    fig.text(0.5, 0.965, "Başlangıç: 6 kullanıcının parçaları", ha="center", va="top",
             fontsize=17, fontweight="bold", color="#1E3A8A")
    fig.text(0.5, 0.905, "Parçalar karışık ve yer bilgisi yok. Parçasını GÖNDERMEYECEK kullanıcıyı seçmek için "
                          "o parçaya tıklayın (ya da 1-6 tuşuna basın).", ha="center", va="top", fontsize=12,
             wrap=True)
    eksenler = []
    for k, (ad, g) in enumerate(hepsi):
        ax = fig.add_subplot(1, len(hepsi), k + 1)
        _goster(ax, g, ad.replace(".png", ""))
        ax.title.set_fontsize(12)
        eksenler.append(ax)

    def isaretle(k):
        secim["k"] = k + 1
        ax = eksenler[k]
        h, w = hepsi[k][1].shape
        ax.plot([0, w - 1], [0, h - 1], color="red", lw=4)
        ax.plot([0, w - 1], [h - 1, 0], color="red", lw=4)
        ax.text(w / 2, h / 2, "GÖNDERMEDİ", ha="center", va="center", color="white", fontsize=12,
                fontweight="bold", bbox=dict(facecolor="red", alpha=0.85, pad=3))
        bilgi.set_text(f"kullanici_{k + 1} parçasını göndermedi. Devam: bir tuşa bas ya da tıkla")
        bilgi.set_color("#B91C1C")
        fig.canvas.draw_idle()
        os.makedirs(ortak.CIKTI_KLASORU, exist_ok=True)
        fig.savefig(os.path.join(ortak.CIKTI_KLASORU, "2_adim0_secim.png"), dpi=110)

    def tikla(ev):
        if secim["k"] is not None:
            plt.close(fig)
        elif ev.inaxes in eksenler:
            isaretle(eksenler.index(ev.inaxes))

    def tus(ev):
        if secim["k"] is not None:
            if ev.key not in ("f", "ctrl+f", "cmd+f"):
                plt.close(fig)
        elif ev.key in [str(i) for i in range(1, len(hepsi) + 1)]:
            isaretle(int(ev.key) - 1)
    bilgi = fig.text(0.5, 0.035, "", ha="center", va="center", fontsize=13, fontweight="bold")
    fig.canvas.mpl_connect("button_press_event", tikla)
    fig.canvas.mpl_connect("key_press_event", tus)
    try:
        fig.canvas.manager.window.raise_()
    except Exception:
        pass
    plt.show()
    return secim["k"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eksik", type=int, default=None, help="parçasını göndermeyen kullanıcı (1-6)")
    ap.add_argument("--parola", default=ortak.VARSAYILAN_PAROLA)
    ap.add_argument("--otomatik", "--gosterme", action="store_true")
    a = ap.parse_args()

    k_yol, d_yol = U.model_yollari(ortak.MODEL_KLASORU)
    if not (os.path.exists(k_yol) and os.path.exists(d_yol)):
        sys.exit("Model dosyaları yok. Önce: python yapboz_demo/egit.py")
    hepsi = ortak.parcalari_yukle()
    if len(hepsi) != ortak.N:
        sys.exit("Önce: python yapboz_demo/hazirla.py")
    eksik = a.eksik
    if eksik is None and not a.otomatik:
        eksik = eksik_sec(hepsi)
    if eksik is None:
        eksik = int(np.random.default_rng().integers(1, ortak.N + 1))
    print(f"kullanici_{eksik} parçasını göndermedi; geri kalan her şey şimdi hesaplanıyor.")
    gelen = [(ad, g) for ad, g in hepsi if ad != f"kullanici_{eksik}.png"]
    adlar = [ad.replace(".png", "") for ad, _ in gelen]
    parcalar = [g for _, g in gelen]
    ph, pw = parcalar[0].shape
    G = Gosterici(a.otomatik)

    # ---- Adım 1 -----------------------------------------------------------
    def ciz1(fig):
        for i, (ad, g) in enumerate(zip(adlar, parcalar)):
            _goster(fig.add_subplot(1, 6, i + 1), g, ad)
        ax = fig.add_subplot(1, 6, 6)
        ax.imshow(np.full((ph, pw), 235, np.uint8), cmap="gray", vmin=0, vmax=255)
        ax.text(pw / 2, ph / 2, f"kullanici_{eksik}\nGÖNDERMEDİ", ha="center", va="center", color="red")
        ax.set_xticks([]), ax.set_yticks([])
    G.adim("Alıcıya 5 parça ulaştı", ciz1,
           f"kullanici_{eksik} parçasını göndermedi. Parçaların yeri bilinmiyor; dosya adı yer bilgisi taşımaz.")

    # ---- Adım 3: kenar devamı tahmini ---------------------------------------
    kenar = U.yukle(k_yol, U.kenar_modeli)
    t0 = time.time()
    D_y, D_d = U.uyumsuzluk_matrisleri(kenar, parcalar)
    sure = time.time() - t0
    adaylar = ortak.en_iyi_dizilimler(D_y, D_d, len(parcalar), adet=30)
    en_iyi = adaylar[0][1]
    # örnek: boş hücreye (göndermeyen kullanıcının yerine) en yakın yatay komşu çifti
    br, bc = divmod(en_iyi.index(None), ortak.SUTUN)
    ciftler = [k for k in range(ortak.N - 1) if k % ortak.SUTUN != ortak.SUTUN - 1
               and en_iyi[k] is not None and en_iyi[k + 1] is not None]
    k_s = min(ciftler, key=lambda k: abs(k // ortak.SUTUN - br) + min(abs(k % ortak.SUTUN - bc),
                                                                         abs(k % ortak.SUTUN + 1 - bc)))
    i_s, j_s = en_iyi[k_s], en_iyi[k_s + 1]
    sonlu = D_y[np.isfinite(D_y)]
    t1 = time.perf_counter()
    tahmin = U._sag_tahmin(kenar, [parcalar[i_s]])[0]                 # canlı U-Net çıkarımı
    t_tahmin = (time.perf_counter() - t1) * 1000
    satir = np.where(np.isfinite(D_y[i_s]), D_y[i_s], -1.0)
    yanlis = int(np.argmax(satir))                     # en uyumsuz aday
    n_param = sum(p.numel() for p in kenar.parameters())
    girdi = parcalar[i_s][:, -U.KENAR_BAGLAM:].astype(np.float32) / 255
    # yakından gösterim için kenarın en dokulu 128 satırı
    W = 128
    y0 = int(np.argmax([girdi[y:y + W].std() for y in range(0, ph - W + 1, 16)]) * 16)
    tah_p = tahmin[y0:y0 + W]
    dogru_p = parcalar[j_s][y0:y0 + W, :U.KENAR_TAHMIN].astype(np.float32) / 255
    yanlis_p = parcalar[yanlis][y0:y0 + W, :U.KENAR_TAHMIN].astype(np.float32) / 255
    ayrac = np.ones((W, 2), np.float32)

    def yan_yana(sag):
        return np.hstack([girdi[y0:y0 + W], ayrac, sag])

    # ---- Adım 2: U-Net mimarisi + bu girdinin ara katman çıktıları -------------
    y_m = min(ph - U.KENAR_H, y0 + 32)
    x_m = U._kenar_girdisi(girdi[None, y_m:y_m + U.KENAR_H])
    kayit, y_cikti = katman_ciktilari(kenar, x_m)
    d_toplam = sum(p.numel() for p in U.doldur_modeli().parameters())

    def ciz_mimari(fig):
        gs = fig.add_gridspec(2, 8, height_ratios=[1.5, 1], hspace=0.3, wspace=0.25)
        ax = fig.add_subplot(gs[0, :])
        mimari_ciz(ax, kenar, kayit, tuple(x_m.shape[1:]), tuple(y_cikti.shape[1:]))
        nokta = lambda n: f"{n:,}".replace(",", ".")
        x0, x1 = ax.get_xlim()
        y_alt = ax.get_ylim()[0]
        ax.text(x0, y_alt + 0.05, f"KenarNet: {nokta(n_param)} parametre\n(derinlik {len(kenar.enc)}, taban 16 kanal)\n"
                                  f"DoldurNet: aynı UNet sınıfı,\nderinlik 4, {nokta(d_toplam)} parametre",
                va="bottom", ha="left", fontsize=9.5, family="monospace")
        ax.text(x1, y_alt + 0.05, "Kod: yapboz_demo/unet_model.py\nclass UNet: satır 38-61\n"
                                  "kenar_modeli / doldur_modeli:\nsatır 64-69",
                va="bottom", ha="right", fontsize=9.5, family="monospace")
        paneller = [("girdi (kenar)", x_m[0, 0].numpy())]
        for ad, t in kayit:
            a = t[0].numpy()
            k = int(np.argmax(a.reshape(a.shape[0], -1).std(1)))      # en etkin kanal
            paneller.append((f"{ad}\n{a.shape[0]} kanal, k{k}", a[k]))
        paneller.append(("çıktı (tahmin)", y_cikti[0, 0].numpy()))
        sec = paneller if len(paneller) <= 8 else paneller[:6] + paneller[-2:]   # girdi, kodlayıcılar, darboğaz, ..., çıktı
        for c, (t, img) in enumerate(sec):
            ax = fig.add_subplot(gs[1, c])
            ax.imshow(img, cmap="gray" if c in (0, len(sec) - 1) else "magma", aspect="auto",
                      interpolation="nearest")
            ax.set_title(t, fontsize=8.5)
            ax.set_xticks([]), ax.set_yticks([])
    G.adim("U-Net mimarisi ve bu girdinin ara katman çıktıları", ciz_mimari,
           f"Şema yüklenen modelden çizildi; boyutlar {adlar[i_s]} kenarı modelden geçerken ölçüldü. "
           "Alt sıra: bu girdi için her katmanın en etkin özellik haritası (şimdi hesaplandı).")

    def ciz2(fig):
        gs = fig.add_gridspec(2, 5, width_ratios=[0.7, 1, 1, 1, 1.05], height_ratios=[1, 0.42], hspace=0.45)
        ax = fig.add_subplot(gs[:, 0])
        _goster(ax, parcalar[i_s], f"{adlar[i_s]}")
        import matplotlib.patches as mp
        ax.add_patch(mp.Rectangle((pw - U.KENAR_BAGLAM, y0), U.KENAR_BAGLAM, W, fill=False, ec="red", lw=2))
        for c, (img, t, r) in enumerate([(tah_p, "U-Net'in tahmini", "blue"),
                                         (dogru_p, f"gerçek komşu {adlar[j_s]}", "green"),
                                         (yanlis_p, f"yanlış aday {adlar[yanlis]}", "red")]):
            ax = fig.add_subplot(gs[0, c + 1])
            ax.imshow(yan_yana(img), cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            ax.axvline(U.KENAR_BAGLAM + 0.5, color=r, lw=2)
            ax.set_title(f"kenar (32 sütun) | {t}", fontsize=10, color=r)
            ax.set_xticks([]), ax.set_yticks([])
            if c > 0:
                hata = np.abs(tah_p[:, :8] - img[:, :8])
                ax2 = fig.add_subplot(gs[1, c + 1])
                ax2.imshow(hata, cmap="hot", vmin=0, vmax=0.6, aspect="auto")
                ax2.set_title(f"|tahmin - kenar| ort. {hata.mean():.3f}", fontsize=10, color=r)
                ax2.set_xticks([]), ax2.set_yticks([])
        ax = fig.add_subplot(gs[:, 4])
        ax.axis("off")
        ax.text(0, 0.98, f"Bu çalıştırma:\nkullanici_{eksik} göndermedi\n\n"
                         f"boş hücre: {KONUM_ADI[en_iyi.index(None)]}\n"
                         f"gösterilen kenar: {adlar[i_s]}\n"
                         f"  -> {adlar[j_s]}\n(boşluğa en yakın çift)\n\n"
                         f"gerçek komşu farkı: {D_y[i_s, j_s]:.4f}\n"
                         f"yanlış aday farkı:  {D_y[i_s, yanlis]:.4f}\n\n"
                         f"{len(adlar)}x{len(adlar)} yatay tablo:\n"
                         f"  en küçük {sonlu.min():.4f}\n  en büyük {sonlu.max():.4f}\n\n"
                         "Model (her çalıştırmada aynı):\n"
                         f"KenarNet {n_param:,} parametre\n\n"
                         "Süre (makineye göre değişir):\n"
                         f"bu kenar: {t_tahmin:.0f} ms (CPU)\n"
                         f"tüm kenarlar: {sure:.1f} sn".replace(",", "."),
                va="top", fontsize=10, family="monospace")
    G.adim("KenarNet (U-Net) kenarın devamını tahmin ediyor", ciz2,
           "Kırmızı kutudaki kenarı gören U-Net, sağına gelecek 16 sütunu tahmin etti (mavi). Tahmin gerçek "
           "komşuyla (yeşil) örtüşüyor, yanlış adayla (kırmızı) örtüşmüyor; alttaki hata haritaları farkı gösterir.")

    # ---- Adım 4: uyum puanları ----------------------------------------------
    def ciz3(fig):
        for k, (D, t) in enumerate([(D_y, "Yatay uyumsuzluk (satır sola, sütun sağa)"),
                                    (D_d, "Dikey uyumsuzluk (satır üste, sütun alta)")]):
            ax = fig.add_subplot(1, 3, k + 1)
            M = np.where(np.isinf(D), np.nan, D)
            ax.imshow(M, cmap="viridis_r")
            ax.set_xticks(range(len(adlar)), [s.replace("kullanici_", "k") for s in adlar])
            ax.set_yticks(range(len(adlar)), [s.replace("kullanici_", "k") for s in adlar])
            for r in range(len(adlar)):
                for c in range(len(adlar)):
                    if r != c:
                        ax.text(c, r, f"{D[r, c]:.2f}", ha="center", va="center", fontsize=7, color="white")
            ax.set_title(t, fontsize=9)
        ax = fig.add_subplot(1, 3, 3)
        ax.axis("off")
        satirlar = [f"{n}. maliyet {m:.4f}  boş: {KONUM_ADI[d.index(None)]}" for n, (m, d) in
                    enumerate(adaylar[:8], start=1)]
        ax.text(0, 1, "En uyumlu dizilimler\n(720 dizilim puanlandı, "
                f"{sure:.1f} sn)\n\n" + "\n".join(satirlar), va="top", family="monospace", fontsize=9)
    G.adim("Kenar uyum puanları ve en iyi dizilimler", ciz3,
           "Her dizilimin maliyeti, yan yana/alt alta gelen kenarların ortalama uyumsuzluğudur. "
           "Liste küçükten büyüğe sıralanır.")

    # ---- Adım 5: yerleştirme + AES doğrulama --------------------------------
    onbellek, mesaj, secilen, sira = {}, None, None, None
    for n, (maliyet, diz) in enumerate(adaylar, start=1):
        m = ortak.coz([None if p is None else parcalar[p] for p in diz], a.parola, onbellek)
        if m is not None:
            mesaj, secilen, sira = m, diz, n
            break
    if mesaj is None:
        sys.exit("U-Net'in en iyi 30 dizilimi AES-GCM doğrulamasından geçmedi; mesaj okunamadı.")
    bos = secilen.index(None)
    yerlesik = [None if p is None else parcalar[p] for p in secilen]
    bos_goruntu = ortak.birlestir(yerlesik, bos_deger=235)

    def ciz4(fig):
        ax = fig.add_subplot(1, 2, 1)
        _goster(ax, bos_goruntu, "U-Net'in yerleştirmesi")
        for k, p in enumerate(secilen):
            r, c = divmod(k, ortak.SUTUN)
            ad = "BOŞ" if p is None else adlar[p].replace("kullanici_", "k")
            ax.text(c * pw + 8, r * ph + 30, ad, color="yellow" if p is not None else "red", fontsize=10,
                    bbox=dict(facecolor="black", alpha=0.6, pad=2))
        ax = fig.add_subplot(1, 2, 2)
        ax.axis("off")
        ax.text(0, 0.8, f"Dizilim U-Net sıralamasında {sira}. sırada.\n\n"
                        f"Her parça bulunduğu konumun parolasıyla okundu.\n"
                        f"Boş konum: {KONUM_ADI[bos]}\n\n"
                        "AES-GCM doğrulaması: GEÇTİ\n(yanlış dizilimde etiket tutmaz, mesaj çıkmaz)",
                va="top", fontsize=11)
    G.adim("Parçalar yerine oturdu ve dizilim doğrulandı", ciz4,
           "Eksik parçanın verisi diğer 5 parçadaki XOR yedeğinden hesaplanır.")

    # ---- Adım 6: dolgu --------------------------------------------------------
    doldur = U.yukle(d_yol, U.doldur_modeli)
    t1 = time.perf_counter()
    kaba, ara = U.eksigi_doldur(doldur, bos_goruntu, bos, ph, pw, ara=True)    # canlı U-Net çıkarımı
    t_dolgu = (time.perf_counter() - t1) * 1000
    d_param = sum(p.numel() for p in doldur.parameters())
    t1 = time.perf_counter()
    dolgu, _ = doku_yama.karma_dolgu(bos_goruntu, bos, ph, pw, kaba)               # doku yamaları
    t_doku = time.perf_counter() - t1
    yerlesik[bos] = kaba
    kaba_birlesim = ortak.birlestir(yerlesik)
    yerlesik[bos] = dolgu
    kurtarilan = ortak.birlestir(yerlesik)
    # yalnızca gösterim için: göndericideki gerçek parçayla karşılaştırma (alıcı bunu bilmez)
    gercek = dict(hepsi)[f"kullanici_{eksik}.png"].astype(np.float32)
    mse = float(np.mean((dolgu.astype(np.float32) - gercek) ** 2))
    d_psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-9))
    d_mae = float(np.mean(np.abs(dolgu.astype(np.float32) - gercek)))

    def ciz5(fig):
        _goster(fig.add_subplot(1, 5, 1), (ara["maske"] * 255).astype(np.uint8),
                f"1) maske (boş hücre: {KONUM_ADI[bos]})")
        _goster(fig.add_subplot(1, 5, 2), ara["girdi"].astype(np.float32), "2) U-Net girdisi (128x96)")
        _goster(fig.add_subplot(1, 5, 3), ara["cikti"].astype(np.float32),
                f"3) U-Net çıktısı: genel yapı\n({t_dolgu:.0f} ms, {d_param / 1e6:.1f} M parametre)", "blue")
        _goster(fig.add_subplot(1, 5, 4), kaba_birlesim, "4) yalnız U-Net ile birleşim\n(bulanık)")
        _goster(fig.add_subplot(1, 5, 5), kurtarilan,
                f"5) + doku yamaları (5 parçadan)\n({t_doku:.1f} sn)", "green")
        fig.text(0.5, 0.09, f"Bu çalıştırma: kullanici_{eksik} dolduruldu. Genel yapıyı U-Net tahmin etti; ince doku, "
                            "alınan 5 parçadan kopyalanan yamalarla eklendi (image quilting). Gerçek parçayla "
                            f"karşılaştırma (yalnızca gösterim için): PSNR {d_psnr:.1f} dB, ortalama mutlak fark "
                            f"{d_mae:.1f} gri düzey.", ha="center", fontsize=10.5, color="#1E3A8A", wrap=True)
    G.adim("DoldurNet (U-Net) + doku yamaları eksik parçayı dolduruyor", ciz5,
           "U-Net'in tahmini bulanık kalır; doku yamaları netlik ekler. Doldurulan bölge yalnızca görseldir, "
           "gizli veri taşımaz (LSB'ler tahmin edilemez).")

    # ---- Adım 7: mesaj --------------------------------------------------------
    def ciz6(fig):
        _goster(fig.add_subplot(1, 2, 1), kurtarilan, "kurtarılan görüntü")
        ax = fig.add_subplot(1, 2, 2)
        ax.axis("off")
        ax.text(0.5, 0.5, "GİZLİ MESAJ\n\n" + mesaj.decode("utf-8"), ha="center", va="center",
                fontsize=15, color="green", wrap=True)
    G.adim("Gizli mesaj", ciz6)
    print(f"Gizli mesaj: {mesaj.decode('utf-8')}")

    cv2.imwrite(os.path.join(ortak.CIKTI_KLASORU, "2_unet_yerlestirme.png"), bos_goruntu)
    cv2.imwrite(os.path.join(ortak.CIKTI_KLASORU, "2_unet_kurtarilan.png"), kurtarilan)
    print(f"Adım görselleri kaydedildi -> {ortak.CIKTI_KLASORU}/2_adim1..{TOPLAM}.png")
    G.son()


if __name__ == "__main__":
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    main()
