"""
Komut satırı aracı: kendi görüntünüze mesaj gizleyin veya gizli mesajı okuyun.

  Gizleme : python stego.py gizle  <görüntü> <çıktı.png> "<mesaj>" <parola>
  Okuma   : python stego.py coz    <stego.png> <parola>
  Kapasite: python stego.py kapasite <görüntü>

Not: Çıktı mutlaka PNG (kayıpsız) olmalıdır; JPEG sıkıştırma gizli veriyi bozar.
"""

import sys

import cv2

from h4_embed import embed_message, max_plaintext_bytes
from h5_extract import extract_message


def main(argv):
    if len(argv) >= 6 and argv[1] == "gizle":
        cover = cv2.imread(argv[2], cv2.IMREAD_GRAYSCALE)
        if cover is None:
            sys.exit(f"Görüntü okunamadı: {argv[2]}")
        if not argv[3].lower().endswith(".png"):
            sys.exit("Çıktı dosyası .png olmalı (kayıpsız).")
        stego, info = embed_message(cover, argv[4].encode("utf-8"), argv[5])
        cv2.imwrite(argv[3], stego)
        print(f"Gizlendi -> {argv[3]} (mod {info['mod']}, {info['kullanilan_bit']} / {info['kapasite_bit']} bit)")
    elif len(argv) >= 4 and argv[1] == "coz":
        stego = cv2.imread(argv[2], cv2.IMREAD_GRAYSCALE)
        try:
            print(extract_message(stego, argv[3]).decode("utf-8"))
        except ValueError:
            sys.exit("Mesaj çözülemedi: parola yanlış ya da görüntü değiştirilmiş.")
    elif len(argv) >= 3 and argv[1] == "kapasite":
        cover = cv2.imread(argv[2], cv2.IMREAD_GRAYSCALE)
        print(f"En uzun mesaj: {max_plaintext_bytes(cover, 'parola-farketmez')} bayt (yaklaşık)")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
