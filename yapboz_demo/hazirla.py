"""
GÖNDERİCİ: Mesajı görüntüye Canny + LSB (+ AES-256) ile gömer ve görüntüyü 6 parçaya böler.
Parçalar karıştırılarak 6 kullanıcıya dağıtılır (parcalar/kullanici_1.png ... kullanici_6.png).
Dosya adından parçanın görüntüdeki yeri anlaşılamaz.

  python yapboz_demo/hazirla.py
  python yapboz_demo/hazirla.py --gorsel benim.png --mesaj "Gizli mesaj" --parola sifre
  python yapboz_demo/hazirla.py --pencere-yok     # gömme adımları penceresini açmadan

Gömmeden sonra bir pencerede her parçanın gömme adımları gösterilir (H2-H4 teknikleri):
LSB ön-maskeleme (pixel & 0xFC) -> Gauss 5x5 -> medyan eşikli Canny -> 3x3 genişletilmiş
gömme haritası -> değişen pikseller. Bir tuşa bas ya da tıkla -> pencere kapanır.
"""

import argparse
import json
import os

import cv2
import numpy as np

import ortak
from h2_canny_mask import get_adaptive_canny_mask  # noqa: E402
from h4_embed import pixel_order, reference_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gorsel", default=None, help="kapak görüntüsü (verilmezse yapboz_demo/palmiye.png)")
    ap.add_argument("--mesaj", default=ortak.VARSAYILAN_MESAJ)
    ap.add_argument("--parola", default=ortak.VARSAYILAN_PAROLA)
    ap.add_argument("--pencere-yok", action="store_true", help="gömme adımları penceresini açma, yalnızca kaydet")
    a = ap.parse_args()

    kapak = ortak.gorsel_oku(a.gorsel)
    print(f"Görüntü: {a.gorsel or ortak.VARSAYILAN_GORSEL}  (gri, {kapak.shape[1]}x{kapak.shape[0]})")
    print(f"Mesaj  : {a.mesaj}")
    gri, stego_parcalar, bilgiler = ortak.gom(kapak, a.mesaj.encode("utf-8"), a.parola, bilgi=True)
    stego = ortak.birlestir(stego_parcalar)
    mse = np.mean((stego.astype(float) - gri) ** 2)
    print(f"Canny + LSB ile 6 parçanın her birine kendi kenar haritasıyla gömüldü. PSNR = "
          f"{10 * np.log10(255 ** 2 / mse):.1f} dB")

    os.makedirs(ortak.PARCA_KLASORU, exist_ok=True)
    for f in os.listdir(ortak.PARCA_KLASORU):
        if f.startswith("kullanici_"):
            os.remove(os.path.join(ortak.PARCA_KLASORU, f))
    sira = np.random.default_rng().permutation(ortak.N)       # karıştır
    for kullanici, konum in enumerate(sira, start=1):
        cv2.imwrite(os.path.join(ortak.PARCA_KLASORU, f"kullanici_{kullanici}.png"), stego_parcalar[konum])
    os.makedirs(ortak.CIKTI_KLASORU, exist_ok=True)
    cv2.imwrite(os.path.join(ortak.CIKTI_KLASORU, "0_kapak_gri.png"), gri)
    cv2.imwrite(os.path.join(ortak.CIKTI_KLASORU, "0_stego_tam.png"), stego)
    # Yalnızca öğretmene/sunum için doğru dizilim (alıcı programları bu dosyayı OKUMAZ).
    with open(os.path.join(ortak.CIKTI_KLASORU, "cevap_anahtari.json"), "w") as f:
        json.dump({f"kullanici_{u}": int(k) for u, k in enumerate(sira, start=1)}, f, indent=1)
    print(f"6 parça karıştırılıp kaydedildi -> {ortak.PARCA_KLASORU}/kullanici_1..6.png")
    print("Konum numaraları: 0 1 2 (üst satır) / 3 4 5 (alt satır)")
    gomme_adimlari(gri, stego_parcalar, bilgiler, a.parola, a.pencere_yok)


def gomme_adimlari(gri, stego_parcalar, bilgiler, parola, pencere_yok):
    """Her parça için H2-H4 adımlarını hesaplar ve tek pencerede gösterir (doğru konumlarında)."""
    import matplotlib
    if pencere_yok:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["figure.raise_window"] = True

    kapak_parcalar = ortak.bol(gri)
    ref_p, gauss_p, canny_p, harita_p, degisen_p = [], [], [], [], []
    for k, (p, s) in enumerate(zip(kapak_parcalar, stego_parcalar)):
        ref = reference_image(p)                                        # LSB ön-maskeleme (0xFC)
        ref_p.append(ref)
        gauss_p.append(cv2.GaussianBlur(ref, (5, 5), 0))                # Gauss 5x5
        kenar, _ = get_adaptive_canny_mask(ref)                         # medyan eşikli Canny
        canny_p.append(kenar)
        P, yuksek, _ = pixel_order(p, ortak._konum_parolasi(parola, k))  # 3x3 genişletilmiş harita
        h = np.zeros(p.size, np.uint8)
        h[P[~yuksek]] = 120                                             # gri: 1 bit
        h[P[yuksek]] = 255                                              # beyaz: 2 bit taşıyabilir
        harita_p.append(h.reshape(p.shape))
        degisen_p.append(cv2.cvtColor((p // 2 + 40).astype(np.uint8), cv2.COLOR_GRAY2RGB))

    def birlestir_rgb(parcalar):
        ph, pw = parcalar[0].shape[:2]
        out = np.zeros((ph * ortak.SATIR, pw * ortak.SUTUN, 3), np.uint8)
        for k, q in enumerate(parcalar):
            r, c = divmod(k, ortak.SUTUN)
            out[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] = q
        return out

    ph, pw = kapak_parcalar[0].shape
    paneller = [("1) LSB ön-maskeleme\n(pixel & 0xFC)", ortak.birlestir(ref_p), "gray"),
                ("2) Gauss bulanıklaştırma\n(5x5)", ortak.birlestir(gauss_p), "gray"),
                ("3) Canny kenarları\n(medyan tabanlı eşik)", ortak.birlestir(canny_p), "gray"),
                ("4) gömme haritası (3x3 genişletme)\nbeyaz: 2 bit, gri: 1 bit", ortak.birlestir(harita_p), "gray"),
                ("5) LSB'si değişen pikseller\n(kırmızı noktalar)", birlestir_rgb(degisen_p), None)]

    fig = plt.figure("Gönderici - gömme adımları", figsize=(15, 8.8))
    fig.subplots_adjust(top=0.80, bottom=0.25, left=0.02, right=0.98, wspace=0.06)
    fig.text(0.5, 0.97, "Gönderici: Canny + LSB gömme adımları (her parça ayrı)", ha="center", va="top",
             fontsize=17, fontweight="bold", color="#1E3A8A")
    fig.text(0.5, 0.92, "Mesaj AES-256-GCM ile şifrelendi; 5 veri + 1 XOR yedek parçasına bölündü. Her görüntü "
                        "parçasının kenar haritası kendi içinden çıkarıldı;\nveri yalnızca harita piksellerinin "
                        "LSB'lerine yazıldı (mavi çizgiler parça sınırları).", ha="center", va="top", fontsize=11.5,
             wrap=True)
    for c, (baslik, img, cmap) in enumerate(paneller):
        ax = fig.add_subplot(1, len(paneller), c + 1)
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
        for r in range(1, ortak.SATIR):
            ax.axhline(r * ph - 0.5, color="#3B82F6", lw=1)
        for cc in range(1, ortak.SUTUN):
            ax.axvline(cc * pw - 0.5, color="#3B82F6", lw=1)
        if cmap is None:                                                # değişen pikselleri işaretle
            for k, (p, s_) in enumerate(zip(kapak_parcalar, stego_parcalar)):
                yy, xx = np.nonzero(s_ != p)
                r, cc = divmod(k, ortak.SUTUN)
                ax.scatter(xx + cc * pw, yy + r * ph, s=9, c="red", marker="o", linewidths=0)
        ax.set_title(baslik, fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])

    satirlar = ["konum  eşikler(alt-üst)  harita pikseli  2 bitlik  gömülen bit  mod  değişen piksel"]
    for k, (b, p, s) in enumerate(zip(bilgiler, kapak_parcalar, stego_parcalar)):
        alt, ust = b["esikler"]
        satirlar.append(f"{k:>5}  {int(alt):>6}-{int(ust):<6}     {b['harita_piksel']:>11,}  "
                        f"{b['iki_bitlik_piksel']:>8,}  {b['kullanilan_bit']:>11,}  {b['mod']:>3}  "
                        f"{int((s != p).sum()):>14,}".replace(",", "."))
    mse = np.mean((ortak.birlestir(stego_parcalar).astype(float) - gri) ** 2)
    not_ = ("mod 1: veri 1 bitlik kapasiteye sığdı, her piksele 1 bit yazıldı"
            if all(b["mod"] == 1 for b in bilgiler) else "mod 2: beyaz piksellere 2 bit yazıldı")
    satirlar.append(f"Tüm görüntü PSNR = {10 * np.log10(255 ** 2 / mse):.1f} dB   ({not_})")
    satirlar.append("Değişen piksel, gömülen bitin yarısı kadar: bitlerin yaklaşık yarısı LSB'de zaten aynıdır.")
    fig.text(0.5, 0.21, "\n".join(satirlar), ha="center", va="top", fontsize=10, family="monospace")
    os.makedirs(ortak.CIKTI_KLASORU, exist_ok=True)
    yol = os.path.join(ortak.CIKTI_KLASORU, "1_gomme_adimlari.png")
    fig.savefig(yol, dpi=90)
    print(f"Gömme adımları görseli -> {yol}")
    if pencere_yok:
        plt.close(fig)
        return
    fig.text(0.5, 0.012, "Kapat: bir tuşa bas ya da tıkla   ·   Tam ekran: f", ha="center", va="bottom",
             fontsize=10, color="gray")

    def kapat(ev):
        if getattr(ev, "key", None) in ("f", "ctrl+f", "cmd+f"):
            return
        plt.close(fig)
    fig.canvas.mpl_connect("key_press_event", kapat)
    fig.canvas.mpl_connect("button_press_event", kapat)
    try:
        fig.canvas.manager.window.raise_()
    except Exception:
        pass
    plt.show()


if __name__ == "__main__":
    main()
