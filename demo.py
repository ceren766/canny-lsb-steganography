"""
CANLI DEMO – tek komut:  python demo.py

Adımlar (her adımdan sonra Enter'a basılır, açılan pencere kapatılınca devam edilir):
  1. Örtü görüntü ve gömme haritasının oluşumu (Gauss -> Canny -> genişletme -> LBP/Sobel puanı)
  2. İki katmanlı gizleme: kısa mesaj DCT'ye, uzun mesaj kenar piksellerine
  3. Orijinal / stego / fark görüntüsü ve PSNR, SSIM
  4. Stego-görüntüden okuma -> "Değiştirilmemiş"
  5. JPEG Q=75 sıkıştırma -> uzun mesaj bozulur, kısa mesaj kurtarılır -> "İşlenmiş"
  6. Histogram eşitleme -> "Ağır işlenmiş"
  7. Yanlış parola -> hiçbir şey okunamaz

Seçenekler:
  python demo.py --hizli           Enter beklemeden çalışır
  python demo.py --pencere-yok     Pencere açmaz, görselleri demo_cikti/ klasörüne kaydeder
  python demo.py --goruntu yol.png Kendi görüntünüzle çalışır (gri tona çevrilir)
"""

import argparse
import os
import sys

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "demo_cikti")
PAROLA = "YZM209-sunum"
KISA = "Samsun Universitesi YZM209 - dayanikli mesaj"
UZUN = ("Bu uzun mesaj goruntunun kenar piksellerinin en dusuk bitlerine gizlendi. "
        "Kayipsiz kayitta eksiksiz okunur, en kucuk islemde bozulur. ") * 12


def baslik(n, metin):
    print("\n" + "=" * 70)
    print(f" ADIM {n}: {metin}")
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hizli", action="store_true")
    ap.add_argument("--pencere-yok", action="store_true")
    ap.add_argument("--goruntu", default=os.path.join(BASE, "data", "standart", "peppers.png"))
    args = ap.parse_args()
    if args.pencere_yok:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import h4_frekans as F
    import h4_hibrit as H
    from h2_canny_mask import get_adaptive_canny_mask
    from h4_embed import build_embedding_map, reference_image
    from metrics import psnr, ssim

    os.makedirs(OUT, exist_ok=True)
    sayac = [0]

    def goster(fig, ad):
        sayac[0] += 1
        yol = os.path.join(OUT, f"{sayac[0]:02d}_{ad}.png")
        fig.savefig(yol, dpi=120, bbox_inches="tight")
        print(f"  [görsel kaydedildi: demo_cikti/{os.path.basename(yol)}]")
        if args.pencere_yok:
            plt.close(fig)
        else:
            print("  (devam etmek için pencereyi kapatın)")
            plt.show()

    def bekle():
        if not args.hizli:
            input("\n  >> Devam etmek için Enter'a basın...")

    def oku(img, etiket):
        r = H.extract(img, PAROLA if etiket != "yanlis" else "yanlis-parola")
        print(f"  Karar           : {r['durum']}")
        print(f"  Katman 1 (DCT)  : {r['katman1'].decode() if r['katman1'] else 'okunamadı'}")
        print(f"  Katman 2 (LSB)  : {('okundu, ' + str(len(r['katman2'])) + ' bayt: ' + r['katman2'][:50].decode() + '...') if r['katman2'] else 'okunamadı'}")
        return r

    g = cv2.imread(args.goruntu, cv2.IMREAD_GRAYSCALE)
    if g is None:
        sys.exit(f"Görüntü okunamadı: {args.goruntu}")

    # 1 ---------------------------------------------------------------------------------
    baslik(1, "Örtü görüntü ve gömme haritası (uzamsal alan)")
    ref = reference_image(g)
    blur = cv2.GaussianBlur(ref, (5, 5), 0)
    edges, thr = get_adaptive_canny_mask(ref)
    dil = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    flat, bitpos, info = build_embedding_map(g, PAROLA + "#lsb", mode=2)
    hmap = np.zeros(g.size, np.uint8)
    hmap[flat[bitpos == 0]] = 120
    hmap[flat[bitpos == 1]] = 255
    print(f"  Görüntü: {os.path.basename(args.goruntu)}, {g.shape[1]}x{g.shape[0]} piksel")
    print(f"  Ön-maskeleme: pixel & 0xFC (son 2 bit sıfırlandı -> alıcı aynı haritayı bulur)")
    print(f"  Uyarlanabilir Canny eşikleri (medyandan): alt={thr[0]}, üst={thr[1]}")
    print(f"  Canny kenar pikseli: {np.count_nonzero(edges)} -> 3x3 genişletme sonrası: {np.count_nonzero(dil)}")
    print(f"  Uzamsal kapasite: {info['kapasite_bit'] // 8} bayt ({info['kapasite_bpp']:.3f} bpp)")
    print(f"  DCT kapasitesi  : {F.message_capacity_bytes(g, 'dct')} bayt (daha az ama dayanıklı)")
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.3))
    for a, im, t in zip(ax, [g, blur, dil, hmap.reshape(g.shape)],
                        ["Örtü görüntü", "Gauss filtresi (5x5)", f"Canny + 3x3 genişletme\n(eşik {thr[0]}-{thr[1]})",
                         "Gömme haritası\n(gri: 1 bit, beyaz: 2 bit; LBP/Sobel puanı)"]):
        a.imshow(im, cmap="gray"); a.set_title(t); a.axis("off")
    plt.tight_layout()
    goster(fig, "gomme_haritasi")
    bekle()

    # 2 ---------------------------------------------------------------------------------
    baslik(2, "İki katmanlı gizleme")
    print(f"  Katman 1 -> 8x8 blok DCT, düşük-orta frekans katsayıları, QIM (Δ=16)")
    print(f"     mesaj: \"{KISA}\" ({len(KISA)} bayt)")
    print(f"  Katman 2 -> kenar piksellerinin LSB'leri")
    print(f"     mesaj: {len(UZUN)} baytlık uzun metin")
    print(f"  (Her iki mesaj gizlenmeden önce AES-256 ile şifrelenir.)")
    try:
        stego, _ = H.embed(g, KISA.encode(), UZUN.encode(), PAROLA)
    except ValueError as e:
        sys.exit(f"  Bu görüntüye mesaj sığmadı ({e}). Daha dokulu/kenarlı bir görüntü deneyin.")
    cv2.imwrite(os.path.join(OUT, "stego.png"), stego)
    print(f"  Stego-görüntü kaydedildi: demo_cikti/stego.png")
    bekle()

    # 3 ---------------------------------------------------------------------------------
    baslik(3, "Göz fark edebilir mi?  Orijinal - stego - fark")
    p, s = psnr(g, stego), ssim(g, stego)
    print(f"  PSNR = {p:.2f} dB  (hedef ≥ 45 dB)   SSIM = {s:.4f}  (hedef ≥ 0,98)")
    d = np.abs(g.astype(int) - stego.astype(int))
    print(f"  Değişen piksel oranı: %{100 * np.mean(d > 0):.1f}, en büyük fark: {d.max()} gri düzey")
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(stego.astype(float) - g))))
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.3))
    ax[0].imshow(g, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Orijinal")
    ax[1].imshow(stego, cmap="gray", vmin=0, vmax=255); ax[1].set_title(f"Stego (PSNR {p:.1f} dB)")
    ax[2].imshow(d * 20, cmap="gray", vmin=0, vmax=255); ax[2].set_title("|Fark| x20")
    ax[3].imshow(spec, cmap="magma"); ax[3].set_title("Farkın FFT genliği (log)")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    goster(fig, "orijinal_stego_fark")
    bekle()

    # 4 ---------------------------------------------------------------------------------
    baslik(4, "Alıcı: stego-görüntüyü okuyor (görüntü değiştirilmedi)")
    oku(stego, "")
    bekle()

    # 5 ---------------------------------------------------------------------------------
    baslik(5, "Görüntü JPEG Q=75 ile sıkıştırıldı (ör. WhatsApp'a gönderildi)")
    jp = cv2.imdecode(cv2.imencode(".jpg", stego, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(os.path.join(OUT, "stego_jpeg75.jpg"), jp)
    print(f"  PSNR(orijinal, JPEG) = {psnr(g, jp):.2f} dB")
    oku(jp, "")
    print("  -> Uzun mesaj bozuldu ama kısa mesaj DCT katmanından kurtarıldı;")
    print("     sistem ayrıca görüntünün işlendiğini fark etti.")
    bekle()

    # 6 ---------------------------------------------------------------------------------
    baslik(6, "Histogram eşitleme uygulandı (doğrusal olmayan gri düzey dönüşümü)")
    he = cv2.equalizeHist(stego)
    oku(he, "")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
    for a, im, t in zip(ax, [stego, jp, he], ["Stego (kayıpsız)", "JPEG Q=75", "Histogram eşitleme"]):
        a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(t); a.axis("off")
    plt.tight_layout()
    goster(fig, "islemler")
    bekle()

    # 7 ---------------------------------------------------------------------------------
    baslik(7, "Yanlış parola ile okuma")
    oku(stego, "yanlis")
    print("\nDemo bitti. Tüm görseller: demo_cikti/")


if __name__ == "__main__":
    main()
