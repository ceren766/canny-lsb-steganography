"""
H4 / H5 – Projenin özgün katkısı: ÇİFT KATMANLI (HİBRİT) GİZLEME ve İŞLENME TESPİTİ.

İki katman, iki farklı görüntü işleme alanında ve farklı amaçlarla aynı görüntüye yazılır:

  Katman 1 – Dayanıklı (frekans alanı): Kısa mesaj, Y kanalının 8x8 blok DCT düşük-orta frekans
             katsayılarına QIM ile gömülür. JPEG (Q ≥ 75), hafif gürültü ve bazı filtrelerden sonra da okunur.
  Katman 2 – Yüksek kapasiteli (uzamsal alan): Uzun mesaj, Canny + morfolojik genişletme + LBP/Sobel
             puanlı gömme haritasındaki piksellerin 1-2 LSB'sine yazılır (h4_embed.py).

Sıra: önce Katman 1, sonra Katman 2. Katman 2'nin değişiklikleri (piksel başına en fazla ±3) DCT
katsayılarını QIM toleransından (Δ/4 = 4) çok daha az bozar; tekrar kodu kalanını düzeltir.

Alıcı tarafında iki katmanın durumu birlikte yorumlanır:
  Katman 2 okunuyor            -> görüntü değiştirilmemiş (kayıpsız)
  Katman 2 bozuk, Katman 1 okunuyor -> görüntü İŞLENMİŞ (sıkıştırma / filtre / gürültü), kısa mesaj kurtarıldı
  ikisi de bozuk               -> görüntü ağır işlenmiş ya da parola yanlış
Böylece sistem hem "kademeli bozulma" sağlar hem de görüntünün işlenip işlenmediğini söyler.
"""

import numpy as np

import h4_frekans as F
from h4_embed import embed_message as lsb_embed
from h5_extract import extract_message as lsb_extract


def embed(img_gray, short_msg: bytes, long_msg: bytes, password: str):
    """Gri görüntüye iki katmanlı gömme. Dönüş: stego, bilgi"""
    if img_gray.ndim != 2:
        raise ValueError("Hibrit mod gri tonlamalı görüntü bekler (renkli için Y kanalını kullanın).")
    s1 = F.embed_message(img_gray, short_msg, password + "#dct", domain="dct")
    s2, info = lsb_embed(s1, long_msg, password + "#lsb")
    return s2, {"katman2": info}


def extract(img_gray, password: str):
    out = {"katman1": None, "katman2": None}
    try:
        out["katman2"] = lsb_extract(img_gray, password + "#lsb")
    except ValueError:
        pass
    try:
        out["katman1"] = F.extract_message(img_gray, password + "#dct", domain="dct")
    except (ValueError, Exception):
        pass
    if out["katman2"] is not None:
        out["durum"] = "Değiştirilmemiş"
    elif out["katman1"] is not None:
        out["durum"] = "İşlenmiş (kısa mesaj kurtarıldı)"
    else:
        out["durum"] = "Ağır işlenmiş veya parola yanlış"
    return out


if __name__ == "__main__":
    import os
    import cv2
    base = os.path.dirname(os.path.abspath(__file__))
    g = cv2.imread(os.path.join(base, "data", "standart", "lena.png"), cv2.IMREAD_GRAYSCALE)
    stego, _ = embed(g, b"Kisa ve dayanikli mesaj", b"Uzun mesaj. " * 200, "parola")
    for name, img in [("kayıpsız", stego),
                      ("JPEG Q=80", cv2.imdecode(cv2.imencode(".jpg", stego, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 0))]:
        r = extract(img, "parola")
        print(f"{name:10s} -> {r['durum']} | katman1: {r['katman1']} | katman2: "
              f"{'okundu' if r['katman2'] else 'bozuk'}")
