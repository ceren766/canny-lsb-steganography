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
| K1 | **Doku ve kenar farkındalıklı gömme haritası:** Canny kenarları 3x3 morfolojik genişletmeyle kalınlaştırılır; her piksele Sobel gradyanı ve LBP/VAR doku kontrastından puan verilir. | Kapasiteyi Lena'da 0,042'den 0,199 bpp'ye çıkarır; veri önce en dokulu bölgelere gider. |
| K2 | **Yüke göre uyarlanabilir bit derinliği:** Mesaj 1 bitlik kapasiteye sığıyorsa her piksele 1 bit, sığmıyorsa yüksek puanlı piksellere 2 bit yazılır. Seçilen mod, ilk pikseldeki bayrakla alıcıya bildirilir. | Küçük mesajlarda kalite korunur (2 bit gömme PSNR'ı ~4 dB düşürüyordu), büyük mesajlarda kapasite artar. |
| K3 | **Parolaya bağlı gezme sırası:** Harita pikselleri, paroladan PBKDF2 ile türetilen tohumla karıştırılır. | Parolasız biri bitleri doğru sırayla okuyamaz; veri görüntüye yayılır. |
| K4 | **Steganaliz ile karşılaştırma:** RS analizi ve artık (residual) görüntüden LBP ile ResNet50 öznitelikleri çıkarıp SVM ve Aşırı Öğrenme Makinesi (ELM) ile sınıflandıran bir dedektör. | Yöntemin tespit edilebilirliğini diğer LSB yöntemleriyle aynı koşullarda ölçer. |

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
| `metrics.py` | H6 | PSNR, SSIM, χ² homojenlik testi, Westfeld χ² saldırısı, RS analizi |
| `h6_quality.py` | H6 | Kalite ölçümleri (3 standart görüntü + 58 görüntülük test seti) |
| `h6_rs_analysis.py` | H6 | RS steganalizi ile 4 yöntemin karşılaştırılması (58 görüntü) |
| `h6_dip_analysis.py` | H6 | Görüntü işleme analizleri (kenar dedektörleri, genişletme, histogram, bit düzlemi, FFT, saldırılar) |
| `h6_steganalysis.py` | H6 | LBP/ResNet50 + SVM/ELM steganaliz dedektörü (K4) |
| `rapor_gorseli.py` | H7 | Rapordaki kanıt görseli |
| `stego.py` | – | Komut satırı aracı |
| `data/standart/` | – | USC-SIPI Lena (4.2.04), Baboon (4.2.03), Peppers (4.2.07), 512x512 gri |
| `data/test_seti/` | – | 58 kayıpsız gri görüntü: USC-SIPI "misc" (40, sentetik test desenleri hariç) + Kodak (18) |
| `data/yamalar/` | – | Test setinden kesilmiş 255 adet 256x256 yama |
| `sonuclar/` | – | Üretilen tablolar (CSV) ve görseller (PNG) |

### Tüm deneyleri yeniden üretmek

```bash
python h2_canny_mask.py      # H2 kanıtı
python h3_aes_capacity.py    # H3 testleri
python h45_test.py           # H4-H5 testleri
python h6_quality.py         # PSNR / SSIM / χ² (~1 dk)
python h6_rs_analysis.py     # RS steganalizi (~40 sn)
python h6_dip_analysis.py    # görüntü işleme analizleri (~10 sn)
python h6_steganalysis.py    # steganaliz (~3 dk, 4 çekirdekli CPU)
python rapor_gorseli.py      # rapor görseli
```

---

## 7. Sonuçlar

Tüm deneyler kayıpsız kaynaklı görüntülerle yapıldı: 3 standart görüntü (USC-SIPI Lena, Baboon, Peppers) ve 58 görüntülük test seti (USC-SIPI "misc" + Kodak).

### 7.1 Doğruluk (H4–H5)

- 3 standart görüntüde 720 baytlık mesaj ve tam kapasite mesajı eksiksiz çözüldü, gönderici ve alıcı haritaları aynı, **BER = 0**.
- 58 görüntünün **58'inde** (her birinde kapasitenin %50'si kadar rastgele mesaj) tam tur başarılı, BER = 0; yanlış parola 58/58 reddedildi.

### 7.2 Kapasite ve kalite (H3, H6)

| Görüntü | Kapasite (bpp) | PSNR, 0,05 bpp (dB) | PSNR, tam kapasite (dB) | SSIM, tam kapasite |
|---|---|---|---|---|
| Lena | 0,199 | 64,13 | 55,20 | 0,99983 |
| Baboon | 0,581 | 64,16 | 50,46 | 0,99970 |
| Peppers | 0,185 | 64,15 | 55,45 | 0,99983 |

**58 görüntülük test seti** (`sonuclar/h6_kalite_test_seti.csv`):

| Ölçüt | Sonuç | Hedef |
|---|---|---|
| Kapasite | medyan 0,208 bpp (0,035–0,800); 53/58 görüntüde ≥ 0,05 | ≥ 0,05 bpp |
| PSNR, tam kapasite | en düşük 49,08 dB, ortalama 54,96 dB | ≥ 45 dB – 58/58 |
| SSIM, tam kapasite | en düşük 0,99778 | ≥ 0,98 – 58/58 |
| χ² homojenlik p, 0,05 bpp | 44/53 görüntüde p > 0,05 | p > 0,05 |
| χ² homojenlik p, tam kapasite | 24/58 görüntüde p > 0,05 | p > 0,05 |

χ² testinin başarısız olduğu görüntüler iki gruptur: (1) histogramı seyrek olanlar (ör. SIPI 7.1.01'de değer aralığında 104 gri düzey hiç kullanılmamış; LSB değişimi bu boş düzeyleri doldurduğu için histogram belirgin değişir), (2) büyük (768x512, 1024x1024) görüntüler: piksel sayısı arttıkça test küçük farkları da anlamlı bulur. Kapasitesi 0,05 bpp altında kalan 5 görüntü düşük kontrastlı/az kenarlı görüntülerdir (SIPI 4.2.02, 7.1.02, 7.1.04, 7.1.08, 7.1.10).

Westfeld χ² saldırısı Baboon'un **orijinalini** de %51,7 olasılıkla "gömülü" işaretledi; dokulu görüntülerde yanlış alarm verdiği için daha güçlü RS analizi kullanıldı (7.4).

### 7.3 Görüntü işleme analizleri

**Kenar dedektörleri (Lena):** Ön-maskeleme olmadan, LSB'ler rastgele değiştirildiğinde kenar haritasının ne kadar korunduğu (IoU):

| Dedektör | Kapasite (bpp) | IoU ön-maskesiz | IoU ön-maskeli |
|---|---|---|---|
| Sobel (Otsu) | 0,117 | %98,29 | %100 |
| Prewitt (Otsu) | 0,117 | %97,83 | %100 |
| LoG (Otsu) | 0,097 | %91,88 | %100 |
| Canny (uyarlanabilir) | 0,042 | %93,27 | %100 |

Ön-maskeleme dört dedektörün hepsinde senkronizasyonu %100 yapıyor. Canny en ince ve en tutarlı kenarları verdiği için seçildi; düşük kapasitesi K1 genişletmesiyle telafi edildi.

**Morfolojik genişletme:** Çekirdek büyüdükçe kapasite artar, PSNR düşer (Lena: 1x1 → 0,063 bpp / 60,1 dB; 3x3 → 0,199 / 55,2; 7x7 → 0,373 / 52,4). 3x3, kapasite ile kalite arasında denge olarak seçildi (`sonuclar/dip_genisletme.png`).

**Histogram, bit düzlemi, FFT:** Tam kapasitede Lena'daki piksellerin %8,3'ü değişti, en büyük fark 3 gri düzey. Değişiklik yalnızca bit-0 ve bit-1 düzlemlerinde; fark görüntüsünün FFT spektrumunda belirgin bir frekans deseni yok (`sonuclar/dip_bit_duzlemi_fft.png`, `dip_histogram.png`).

### 7.4 Steganaliz (K4)

**RS analizi** (Fridrich vd. 2001), LSB değiştirmeye karşı en bilinen yapısal saldırılardan biridir ve gömme oranını tahmin eder. 58 görüntülük sette, her yük oranında tüm yöntemler önerilen yöntemin kapasitesinin yettiği aynı görüntülerde ölçüldü. **AUC = 0,5 → tespit edilemez, 1,0 → kesin tespit.**

| Yük | Sıralı LSB | Rastgele LSB | Canny-LSB | **Önerilen** |
|---|---|---|---|---|
| 0,02 bpp (58 görüntü) | 0,629 | 0,620 | 0,528 (47) | **0,537** |
| 0,05 bpp (53 görüntü) | 0,753 | 0,740 | 0,571 (26) | **0,577** |
| 0,10 bpp (47 görüntü) | 0,865 | 0,852 | kapasite yetersiz | **0,656** |

Yorum: Önerilen yöntem RS tahminini klasik LSB yöntemlerine göre yaklaşık 3,5 kat daha az artırıyor (0,10 bpp'de +0,031'e karşı +0,10–0,11). Canny-LSB benzer gizlilik sağlıyor ama 0,05 bpp'yi yalnızca 26 görüntüde taşıyabiliyor, 0,10 bpp'yi hiçbirinde taşıyamıyor; önerilen yöntem 47 görüntüde taşıyor. Kenar ve doku bölgelerindeki piksel grupları RS'nin "düzenli/tekil" ayrımında zaten düzensiz olduğundan, buraya yapılan değişiklik RS istatistiğini az etkiliyor.

**LBP/ResNet50 + SVM/ELM dedektörü:** 255 kayıpsız yamada (gruplu 5 katlı çapraz doğrulama) hiçbir yöntemi ≤ 0,10 bpp'de ayırt edemedi (doğruluk %48–53). Aynı dedektör, ilk denemede kullanılan JPEG kaynaklı yamalarda %59–76 doğruluk vermişti; yani o sonuç yöntemlerden çok JPEG sıkıştırma izlerine bağlıydı. ImageNet'te eğitilmiş ResNet50 öznitelikleri ±1'lik değişimlere duyarlı değil. Tablo: `sonuclar/h6_steganaliz.csv`.

---

## 8. Sınırlılıklar

- **Kayıpsız format zorunlu.** Gauss gürültüsü (σ=1), medyan filtre veya JPEG sonrasında mesaj çözülemiyor (BER 0,22–0,51). Tuz-biber gürültüsünde bit hatası çok az (BER ≤ 0,0005) olsa da kenar haritası değiştiği için sıra bozuluyor. AES-GCM bu bozulmaları her zaman tespit ediyor; yanlış bir mesaj asla "doğru" gibi gösterilmiyor.
- **χ² homojenlik ölçütü** seyrek histogramlı ve büyük görüntülerde, özellikle tam kapasitede sağlanamıyor (24/58).
- **Düşük kenarlı görüntüler:** 5/58 görüntüde kapasite 0,05 bpp'nin altında.
- **Yalnızca gri tonlama.** Renkli görüntüler gri tona çevrilerek işleniyor.

## 9. Gelecek çalışmalar

- Hata düzeltme kodu (ör. Reed-Solomon) ile hafif gürültüye dayanıklılık.
- Renkli görüntülerde YCbCr dönüşümüyle kapasiteyi artırma.
- Steganaliz için uçtan uca eğitilmiş bir CNN (ör. SRNet) ile daha güçlü değerlendirme.
- χ² başarısını artırmak için histogramı koruyan gömme (ör. boş gri düzeyleri doldurmayan piksel seçimi).

## 10. Kaynaklar

- [4] Islam, Modi, Gupta (2014); [5] Bassil (2012); [6] Jan vd. (2023); [7] Marwah vd. (2024); [8] Singh vd. (2025) – Öneri Formu Tablo 4.1
- [9] Canny, J. (1986). A computational approach to edge detection. IEEE TPAMI.
- [10] Westfeld, A., Pfitzmann, A. (2000). Attacks on steganographic systems.
- [11] NIST FIPS 197 – Advanced Encryption Standard.
- [12] Wang, Z. vd. (2004). Image quality assessment: from error visibility to structural similarity.
- USC-SIPI Image Database, "misc" cilt; Kodak Lossless True Color Image Suite.
- Ojala, T. vd. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI.
- Fridrich, J., Goljan, M., Du, R. (2001). Reliable detection of LSB steganography in color and grayscale images. ACM Multimedia Workshop.
- Fridrich, J., Kodovsky, J. (2012). Rich models for steganalysis of digital images. IEEE TIFS.
- He, K. vd. (2016). Deep residual learning for image recognition. CVPR.
- Huang, G.-B. vd. (2006). Extreme learning machine: theory and applications. Neurocomputing.
