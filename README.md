# Uzamsal ve Frekans Alanında Görüntü Steganografisi

YZM209 Sayısal Görüntü İşleme dersi projesi (Samsun Üniversitesi, 2026-2027 Güz) – Ceren Cenikli.

Bir mesaj gri veya renkli bir görüntüye üç yolla gizlenir ve 14 görüntü işleme işlemine karşı karşılaştırılır:

- **Uzamsal:** Gauss + uyarlanabilir Canny + morfolojik genişletme + LBP/Sobel ile seçilen kenar piksellerine LSB (yüksek kapasite)
- **DCT:** 8x8 blok DCT düşük-orta frekans katsayılarına QIM (JPEG'e dayanıklı, renkli görüntüde YCbCr Y kanalı)
- **DWT:** 2 seviyeli Haar dalgacık LH2/HL2 bantlarına QIM (tuz-biber gürültüsüne dayanıklı)
- **Hibrit (özgün katkı):** DCT katmanı + uzamsal katman; görüntünün işlenip işlenmediğini de söyler

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python stego.py gizle data/standart/baboon.png gizli.png "Merhaba" parolam dct
python stego.py coz gizli.png parolam dct
```

**Canlı demo:** `python demo.py` (adım adım anlatım: **[DEMO.md](DEMO.md)**)

Ayrıntılar, deneyler ve sonuçlar: **[KILAVUZ.md](KILAVUZ.md)**
