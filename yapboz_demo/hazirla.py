"""
GÖNDERİCİ: Mesajı görüntüye Canny + LSB (+ AES-256) ile gömer ve görüntüyü 6 parçaya böler.
Parçalar karıştırılarak 6 kullanıcıya dağıtılır (parcalar/kullanici_1.png ... kullanici_6.png).
Dosya adından parçanın görüntüdeki yeri anlaşılamaz.

  python yapboz_demo/hazirla.py
  python yapboz_demo/hazirla.py --gorsel benim.png --mesaj "Gizli mesaj" --parola sifre
"""

import argparse
import json
import os

import cv2
import numpy as np

import ortak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gorsel", default=None, help="kapak görüntüsü (verilmezse yapboz_demo/palmiye.png)")
    ap.add_argument("--mesaj", default=ortak.VARSAYILAN_MESAJ)
    ap.add_argument("--parola", default=ortak.VARSAYILAN_PAROLA)
    a = ap.parse_args()

    kapak = ortak.gorsel_oku(a.gorsel)
    print(f"Görüntü: {a.gorsel or ortak.VARSAYILAN_GORSEL}  (gri, {kapak.shape[1]}x{kapak.shape[0]})")
    print(f"Mesaj  : {a.mesaj}")
    gri, stego_parcalar = ortak.gom(kapak, a.mesaj.encode("utf-8"), a.parola)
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


if __name__ == "__main__":
    main()
