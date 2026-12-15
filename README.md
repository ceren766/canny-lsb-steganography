# Canny + LSB Ön-Maskeleme + AES-256 Güvenli Steganografi

YZM209 Sayısal Görüntü İşleme dersi projesi (Samsun Üniversitesi, 2026-2027 Güz) – Ceren Cenikli.

Mesaj AES-256-GCM ile şifrelenir ve gri tonlamalı görüntünün kenar/doku bölgelerindeki piksellerin
en düşük anlamlı bitlerine gizlenir. Gömme haritası `pixel & 0xFC` referansından üretildiği için alıcı
aynı haritayı yeniden bulur.

```bash
pip install -r requirements.txt
python stego.py gizle data/standart/baboon.png gizli.png "Merhaba" parolam
python stego.py coz gizli.png parolam
```

Ayrıntılı açıklama, deneyler ve sonuçlar için **[KILAVUZ.md](KILAVUZ.md)** dosyasına bakın.
