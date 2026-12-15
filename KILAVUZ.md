# Güvenli Steganografi Sistemi – Kullanım ve Anlama Kılavuzu

- **Proje:** Uyarlanabilir Canny Kenar Tespiti, LSB Ön-Maskeleme ve AES-256 Şifreleme Tabanlı Güvenli Steganografi Sistemi
- **Ders:** YZM209 – Sayısal Görüntü İşleme (2026-2027 Güz), Samsun Üniversitesi Yazılım Mühendisliği
- **Hazırlayan:** Ceren Cenikli (251478097)
- **Kod deposu:** https://github.com/ceren766/canny-lsb-steganography

Bu kılavuz, projeyi hiç bilmeyen birinin sistemi anlaması, çalıştırması ve sonuçları yorumlaması için yazıldı.

---

## 1. Proje ne yapıyor?

**Steganografi**, bir mesajı başka bir verinin içine, varlığı fark edilmeyecek şekilde gizleme sanatıdır. Şifreleme mesajı okunamaz yapar; steganografi ise mesajın *var olduğunu* gizler. Bu proje ikisini birlikte kullanır:

1. Mesaj önce **AES-256** ile şifrelenir. Görüntüden çıkarılsa bile parola olmadan okunamaz.
2. Şifreli bitler, gri tonlamalı bir fotoğrafın **kenar bölgelerindeki piksellerin en düşük anlamlı bitlerine (LSB)** yazılır.

Bir pikselin değeri 0–255 arasındadır. En düşük bit değiştiğinde parlaklık en fazla 1 birim değişir ve göz bunu fark etmez. Kenarlar ve dokulu bölgeler zaten "hareketli" olduğu için buradaki küçük değişiklikler hem göze hem de istatistiksel testlere daha az belli olur.

### Basit örnek

| | İkili değer | Ondalık |
|---|---|---|
| Orijinal piksel | 1011 010**0** | 180 |
| Gizlenecek bit: 1 | 1011 010**1** | 181 |

Göz 180 ile 181 arasındaki farkı göremez.

---

## 2. Sistem nasıl çalışıyor?

**Gönderici (gizleme):**

1. **[H3] Şifreleme:** Mesaj, paroladan türetilen 256 bitlik anahtarla AES-GCM ile şifrelenir; önüne 32 bitlik uzunluk başlığı eklenir ve bit dizisine çevrilir.
2. **[H2] Referans ve kenarlar:** Örtü görüntünün son iki biti sıfırlanır (`pixel & 0xFC`), Gauss ile yumuşatılır, medyan tabanlı eşiklerle Canny kenarları çıkarılır.
3. **[K1] Gömme haritası:** Kenarlar 3x3 genişletilir; her piksele Sobel gradyanı ve LBP doku kontrastından puan verilir.
4. **[K2, K3] Sıra ve mod:** Pikseller paroladan türetilen tohumla karıştırılır; mesaj 1 bite sığıyorsa 1 bit, sığmıyorsa yüksek puanlı piksellere 2 bit yazılır.
5. **[H4] Gömme:** Bitler LSB'lere yazılır, stego-görüntü PNG olarak kaydedilir.

**Alıcı (çözme):**

1. Stego-görüntünün `pixel & 0xFC` referansından aynı gömme haritası ve aynı sıra üretilir.
2. **[H5]** İlk pikselden mod bayrağı, ardından 32 bitlik uzunluk başlığı okunur.
3. Kalan bitler okunur, AES-GCM ile çözülür ve doğrulanır; parola yanlışsa ya da görüntü bozulmuşsa hata verilir.


### Kritik fikir: ön-maskeleme (senkronizasyon)

Alıcı, verinin hangi piksellerde olduğunu bilmek için kenar haritasını yeniden çıkarmak zorundadır. Ama gömme işlemi pikselleri değiştirdiği için stego-görüntüdeki kenarlar orijinalden farklı çıkabilir. Bu "kenar haritası kayması" sorunudur (ön-maskeleme olmadan Lena'da Canny IoU %93,34, sentetik görüntüde %76,56).

Çözüm: Kenar haritası, gömmenin değiştirdiği bitler **sıfırlanmış** görüntüden çıkarılır. Gömme yalnızca bit-0 ve bit-1'i değiştirir; harita ise `pixel & 0xFC` (son iki bit sıfır) görüntüsünden hesaplanır. Bu yüzden gönderici ve alıcı **birebir aynı** haritayı bulur (IoU %100, 3 görüntüde doğrulandı).

---

## 3. Projenin özgün katkıları

| Kod | Katkı | Neden önemli |
|---|---|---|
| K1 | **Doku ve kenar farkındalıklı gömme haritası:** Canny kenarları 3x3 morfolojik genişletmeyle kalınlaştırılır; her piksele Sobel gradyanı ve LBP/VAR doku kontrastından puan verilir. | Kapasiteyi Lena'da 0,042'den 0,200 bpp'ye çıkarır; veri önce en dokulu bölgelere gider. |
| K2 | **Yüke göre uyarlanabilir bit derinliği:** Mesaj 1 bitlik kapasiteye sığıyorsa her piksele 1 bit, sığmıyorsa yüksek puanlı piksellere 2 bit yazılır. Seçilen mod, ilk pikseldeki bayrakla alıcıya bildirilir. | Küçük mesajlarda kalite korunur (2 bit gömme PSNR'ı ~4 dB düşürüyordu), büyük mesajlarda kapasite artar. |
| K3 | **Parolaya bağlı gezme sırası:** Harita pikselleri, paroladan PBKDF2 ile türetilen tohumla karıştırılır. | Parolasız biri bitleri doğru sırayla okuyamaz; veri görüntüye yayılır. |
| K4 | **Derin öznitelik + LBP tabanlı steganaliz dedektörü:** Artık (residual) görüntüden LBP ve ResNet50 öznitelikleri çıkarılır, SVM ve Aşırı Öğrenme Makinesi (ELM) ile sınıflandırılır. | Yöntemin tespit edilebilirliğini diğer LSB yöntemleriyle aynı koşullarda ölçer. |

---

## 4. Kurulum

Python 3.10 veya üstü gerekir.

```bash
git clone https://github.com/ceren766/canny-lsb-steganography
cd canny-lsb-steganography
pip install -r requirements.txt
```

`tensorflow-cpu` yalnızca steganaliz deneyi (`h6_steganalysis.py`) için gerekir. İlk çalıştırmada ResNet50 ağırlıkları (~95 MB) otomatik indirilir.

---

## 5. Hızlı kullanım: kendi mesajınızı gizleyin

```bash
# Gizle (çıktı mutlaka .png olmalı)
python stego.py gizle data/standart/baboon.png gizli.png "Merhaba, bu gizli bir mesaj." parolam123

# Oku
python stego.py coz gizli.png parolam123

# Görüntüye en fazla kaç bayt sığar?
python stego.py kapasite data/standart/lena.png
```

Yanlış parola girilirse "Mesaj çözülemedi" uyarısı verilir. Görüntüyü JPEG olarak kaydetmek, yeniden boyutlandırmak veya filtrelemek gizli veriyi bozar (bkz. Bölüm 8).

---

## 6. Dosyalar ve hedefler

| Dosya | Hedef | Ne yapar |
|---|---|---|
| `h2_canny_mask.py` | H2 | LSB ön-maskeleme, Gauss, medyan tabanlı uyarlanabilir Canny, kenar IoU |
| `h3_aes_capacity.py` | H3 | AES-256-GCM, PBKDF2 anahtar, 32 bit başlık, bit dönüşümü, kapasite kontrolü |
| `h4_embed.py` | H4 | Gömme haritası (K1), 1/2 bit modu (K2), parolaya bağlı sıra (K3), gömme |
| `h5_extract.py` | H5 | Veri çıkarma, AES çözme, BER |
| `h45_test.py` | H4–H5 | Tam tur, BER, yanlış parola, kapasite testleri ve kanıt görseli |
| `baselines.py` | H6 | Karşılaştırma yöntemleri: sıralı LSB, rastgele LSB, Canny-LSB |
| `metrics.py` | H6 | PSNR, SSIM, χ² homojenlik testi, Westfeld χ² saldırısı |
| `h6_quality.py` | H6 | Kalite ölçümleri |
| `h6_dip_analysis.py` | H6 | Görüntü işleme analizleri (kenar dedektörleri, genişletme, histogram, bit düzlemi, FFT, saldırılar) |
| `h6_steganalysis.py` | H6 | Steganaliz dedektörü (K4) |
| `rapor_gorseli.py` | H7 | Rapordaki kanıt görseli |
| `stego.py` | – | Komut satırı aracı |
| `data/standart/` | – | Lena, Baboon, Fruits (512x512 gri) |
| `data/yamalar/` | – | Steganaliz için 209 adet 256x256 gri yama (60 kaynak fotoğraf) |
| `sonuclar/` | – | Üretilen tablolar (CSV) ve görseller (PNG) |

### Tüm deneyleri yeniden üretmek

```bash
python h2_canny_mask.py      # H2 kanıtı
python h3_aes_capacity.py    # H3 testleri
python h45_test.py           # H4-H5 testleri
python h6_quality.py         # PSNR / SSIM / χ²
python h6_dip_analysis.py    # görüntü işleme analizleri (~10 sn)
python h6_steganalysis.py    # steganaliz (~3 dk, 4 çekirdekli CPU)
python rapor_gorseli.py      # rapor görseli
```

---

## 7. Sonuçlar

### 7.1 Doğruluk (H4–H5)

Lena, Baboon ve Fruits'te (512x512) 720 baytlık mesaj ve tam kapasite mesajı için: gönderici ve alıcı haritaları aynı, mesaj eksiksiz çözüldü, **BER = 0**. Yanlış parola ve kapasiteyi aşan mesaj reddedildi.

### 7.2 Kapasite ve kalite (H3, H6)

| Görüntü | Kapasite (bpp) | PSNR, 0,05 bpp (dB) | PSNR, tam kapasite (dB) | SSIM, tam kapasite |
|---|---|---|---|---|
| Lena | 0,200 | 64,14 | 55,19 | 0,99983 |
| Baboon | 0,590 | 64,19 | 50,46 | 0,99971 |
| Fruits | 0,216 | 64,24 | 54,74 | 0,99962 |

Hedefler: kapasite ≥ 0,05 bpp, PSNR ≥ 45 dB, SSIM ≥ 0,98 – üçü de sağlandı. χ² homojenlik testinde tüm durumlarda p = 1,00 (> 0,05): orijinal ve stego histogramları arasında anlamlı fark yok.

Not: Westfeld χ² saldırısı Baboon'un **orijinalini** de %98,7 olasılıkla "gömülü" işaretledi. Bu test, bu tür dokulu görüntülerde yanlış alarm verdiği için tek başına güvenilir değil; bu yüzden K4 dedektörü kuruldu.

### 7.3 Görüntü işleme analizleri

**Kenar dedektörleri (Lena):** Ön-maskeleme olmadan, LSB'ler rastgele değiştirildiğinde kenar haritasının ne kadar korunduğu (IoU):

| Dedektör | Kapasite (bpp) | IoU ön-maskesiz | IoU ön-maskeli |
|---|---|---|---|
| Sobel (Otsu) | 0,117 | %98,38 | %100 |
| Prewitt (Otsu) | 0,117 | %98,47 | %100 |
| LoG (Otsu) | 0,098 | %92,17 | %100 |
| Canny (uyarlanabilir) | 0,042 | %93,34 | %100 |

Ön-maskeleme dört dedektörün hepsinde senkronizasyonu %100 yapıyor. Canny en ince ve en tutarlı kenarları verdiği için seçildi; düşük kapasitesi K1 genişletmesiyle telafi edildi.

**Morfolojik genişletme:** Çekirdek büyüdükçe kapasite artar, PSNR düşer (Lena: 1x1 → 0,063 bpp / 60,2 dB; 3x3 → 0,200 / 55,2; 7x7 → 0,375 / 52,4). 3x3, kapasite ile kalite arasında denge olarak seçildi. Grafik: `sonuclar/dip_genisletme.png`.

**Histogram, bit düzlemi, FFT:** Tam kapasitede Lena'daki piksellerin %8,3'ü değişti, en büyük fark 3 gri düzey. Bit düzlemi görselinde değişiklik yalnızca bit-0 ve bit-1'de görülüyor; fark görüntüsünün FFT spektrumu belirgin bir frekans deseni içermiyor (`sonuclar/dip_bit_duzlemi_fft.png`, `dip_histogram.png`).

### 7.4 Steganaliz (K4)

Dedektör 209 yama üzerinde, aynı fotoğrafın yamaları hem eğitimde hem testte olmayacak şekilde 5 katlı çapraz doğrulamayla sınandı. **%50 doğruluk = dedektör yazı-tura atıyor (tespit edilemez).**

En güçlü dedektör (LBP + SVM), aynı 159 yamada, 0,05 bpp yükte:

| Yöntem | Tespit doğruluğu |
|---|---|
| Rastgele LSB | %73,2 |
| **Önerilen** | **%61,0** |
| Sıralı LSB | %60,4 |
| Canny-LSB (76 yama, kapasitesi yetenler) | %59,2 |

Yorum: Önerilen yöntem, klasik rastgele LSB'ye göre belirgin şekilde daha zor tespit ediliyor ve sıralı LSB ile benzer düzeyde. Canny-LSB benzer gizlilik sunuyor ama kapasitesi çoğu yamada yetersiz kaldığı için 0,10 bpp'de hiç kullanılamadı; önerilen yöntem aynı yükü 141 yamada taşıyabildi. ImageNet'te eğitilmiş ResNet50 öznitelikleri ±1'lik LSB değişimlerine zayıf duyarlı (en fazla %61,7), bu yüzden dört dedektörün topluluğu en iyi tekil dedektörün gerisinde kaldı. Tüm tablo: `sonuclar/h6_steganaliz.csv`.

---

## 8. Sınırlılıklar

- **Kayıpsız format zorunlu.** Gauss gürültüsü (σ=1), medyan filtre veya JPEG sıkıştırmadan sonra mesaj çözülemiyor (BER 0,23–0,52). Tuz-biber gürültüsünde bit hatası çok az (BER ≤ 0,0014) olsa da kenar haritası değiştiği için sıra bozuluyor. AES-GCM bu bozulmaları her zaman tespit ediyor, yani yanlış bir mesaj asla "doğru" gibi gösterilmiyor.
- **Yalnızca gri tonlama.** Renkli görüntüler gri tona çevrilerek işleniyor.
- **Veri seti küçük.** Steganaliz 209 yama ile yapıldı; BOSSbase gibi büyük veri setleriyle tekrarlanması sonuçları güçlendirir.
- Lena, Baboon ve Fruits görüntüleri OpenCV örnek verisinden (JPEG kaynaklı) alınıp 512x512 gri PNG'ye çevrildi.

## 9. Gelecek çalışmalar

- Hata düzeltme kodu (ör. Reed-Solomon) ile hafif gürültüye dayanıklılık.
- Renkli görüntülerde YCbCr dönüşümüyle kapasiteyi artırma.
- Steganaliz için uçtan uca eğitilmiş bir CNN ile daha güçlü değerlendirme.

## 10. Kaynaklar

- [4] Islam, Modi, Gupta (2014); [5] Bassil (2012); [6] Jan vd. (2023); [7] Marwah vd. (2024); [8] Singh vd. (2025) – Öneri Formu Tablo 4.1
- [9] Canny, J. (1986). A computational approach to edge detection. IEEE TPAMI.
- [10] Westfeld, A., Pfitzmann, A. (2000). Attacks on steganographic systems.
- [11] NIST FIPS 197 – Advanced Encryption Standard.
- [12] Wang, Z. vd. (2004). Image quality assessment: from error visibility to structural similarity.
- Ojala, T. vd. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI.
- Fridrich, J., Kodovsky, J. (2012). Rich models for steganalysis of digital images. IEEE TIFS.
- He, K. vd. (2016). Deep residual learning for image recognition. CVPR.
- Huang, G.-B. vd. (2006). Extreme learning machine: theory and applications. Neurocomputing.
