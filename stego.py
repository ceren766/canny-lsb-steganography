"""
Komut satırı aracı: kendi görüntünüze mesaj gizleyin veya gizli mesajı okuyun.

  Gizleme : python stego.py gizle  <görüntü> <çıktı.png> "<mesaj>" <parola> [alan]
  Okuma   : python stego.py coz    <stego.png> <parola> [alan]
  Hibrit  : python stego.py hibrit <görüntü> <çıktı.png> "<kısa mesaj>" "<uzun mesaj>" <parola>
  Hibrit oku: python stego.py hibrit-coz <stego> <parola>
  Kapasite: python stego.py kapasite <görüntü>

alan: uzamsal (varsayılan, kenar-LSB, yüksek kapasite, yalnızca kayıpsız)
      dct     (8x8 blok DCT + QIM, JPEG Q≥75'e dayanıklı, renkli görüntüde Y kanalı)
      dwt     (Haar dalgacık + QIM, tuz-biber gürültüsüne dayanıklı)
Not: Çıktı .png olmalıdır. Uzamsal alan JPEG'e dayanmaz.
"""

import sys

import cv2

import h4_frekans as F
import h4_hibrit as H
from h4_embed import embed_message, max_plaintext_bytes
from h5_extract import extract_message


def read(path, color):
    img = cv2.imread(path, cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Görüntü okunamadı: {path}")
    return img


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "gizle" and len(argv) >= 6:
        alan = argv[6] if len(argv) > 6 else "uzamsal"
        if not argv[3].lower().endswith(".png"):
            sys.exit("Çıktı dosyası .png olmalı (kayıpsız).")
        img = read(argv[2], color=alan in ("dct", "dwt"))
        if alan == "uzamsal":
            stego, info = embed_message(img, argv[4].encode("utf-8"), argv[5])
            print(f"Gizlendi (uzamsal, mod {info['mod']}) -> {argv[3]}")
        else:
            stego = F.embed_message(img, argv[4].encode("utf-8"), argv[5], alan)
            print(f"Gizlendi ({alan.upper()}-QIM, {'renkli/Y kanalı' if img.ndim == 3 else 'gri'}) -> {argv[3]}")
        cv2.imwrite(argv[3], stego)
    elif cmd == "coz" and len(argv) >= 4:
        alan = argv[4] if len(argv) > 4 else "uzamsal"
        img = read(argv[2], color=alan in ("dct", "dwt"))
        try:
            msg = extract_message(img, argv[3]) if alan == "uzamsal" else F.extract_message(img, argv[3], alan)
            print(msg.decode("utf-8"))
        except Exception:
            sys.exit("Mesaj çözülemedi: parola/alan yanlış ya da görüntü değiştirilmiş.")
    elif cmd == "hibrit" and len(argv) >= 7:
        stego, _ = H.embed(read(argv[2], False), argv[4].encode(), argv[5].encode(), argv[6])
        cv2.imwrite(argv[3], stego)
        print(f"İki katman gizlendi -> {argv[3]}")
    elif cmd == "hibrit-coz" and len(argv) >= 4:
        r = H.extract(read(argv[2], False), argv[3])
        print("Durum   :", r["durum"])
        print("Katman 1:", r["katman1"].decode() if r["katman1"] else "-")
        print("Katman 2:", r["katman2"].decode() if r["katman2"] else "-")
    elif cmd == "kapasite" and len(argv) >= 3:
        g = read(argv[2], False)
        print(f"Uzamsal: {max_plaintext_bytes(g, 'x')} bayt | DCT: {F.message_capacity_bytes(g, 'dct')} bayt | "
              f"DWT: {F.message_capacity_bytes(g, 'dwt')} bayt")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
