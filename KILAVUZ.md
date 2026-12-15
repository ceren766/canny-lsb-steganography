# Uzamsal ve Frekans Alanında Görüntü Steganografisi – Kullanım ve Anlama Kılavuzu

- **Proje:** Uyarlanabilir Canny Kenar Tespiti, LSB Ön-Maskeleme ve AES-256 Şifreleme Tabanlı Güvenli Steganografi Sistemi
- **Ders:** YZM209 – Sayısal Görüntü İşleme (2026-2027 Güz), Samsun Üniversitesi Yazılım Mühendisliği
- **Hazırlayan:** Ceren Cenikli (251478097)
- **Kod deposu:** https://github.com/ceren766/canny-lsb-steganography

Bu kılavuz, projeyi hiç bilmeyen birinin sistemi anlaması, çalıştırması ve sonuçları yorumlaması için yazıldı.

---

## 1. Proje ne yapıyor?

**Steganografi**, bir mesajı bir görüntünün içine, görüntüye bakan kişinin fark edemeyeceği şekilde gizlemektir. Bu projenin asıl sorusu bir görüntü işleme sorusudur:

> Bir mesajı görüntünün **uzamsal alanında** (piksel değerleri) mi, yoksa **frekans alanında** (DCT / dalgacık katsayıları) mı gizlemeliyiz? Hangisi daha çok veri taşır, hangisi gözle daha az fark edilir, hangisi görüntü sıkıştırıldığında, filtrelendiğinde veya gürültü eklendiğinde ayakta kalır?

Proje bu soruyu üç yöntem ve bunları birleştiren **çift katmanlı (hibrit)** bir yöntemle, 58 standart görüntü ve 14 görüntü işleme işlemi üzerinde cevaplar. Mesaj gizlenmeden önce AES-256 ile şifrelenir; bu, mesajı rastgele bitlere çeviren yardımcı bir adımdır.

## 2. Kullanılan sayısal görüntü işleme konuları

| Ders konusu | Projede nerede kullanılıyor |
|---|---|
| Piksel, bit düzlemi, gri düzey | LSB gömme; `pixel & 0xFC` ön-maskeleme; bit düzlemi dilimleme analizi |
| Uzamsal filtreleme (Gauss, Sobel) | Gürültü azaltma, gradyan büyüklüğü ile kenar gücü |
| Kenar tespiti (Canny, Sobel, Prewitt, LoG) | Gömme haritası; 4 dedektörün karşılaştırması |
| Morfolojik işlemler (genişletme) | İnce Canny kenarlarını kalınlaştırarak kapasite artırma |
| Doku analizi (LBP) | Pikselleri doku karmaşıklığına göre sıralama |
| Eşikleme (medyan tabanlı, Otsu) | Uyarlanabilir Canny eşikleri; Sobel/Prewitt/LoG ikilileştirme |
| Renk uzayları (RGB → YCbCr) | Renkli görüntüde yalnızca parlaklık (Y) kanalına gömme |
| Ayrık Kosinüs Dönüşümü (DCT), JPEG | 8x8 blok DCT; katsayı bandının JPEG niceleme tablosuna göre seçimi |
| Dalgacık dönüşümü (Haar DWT) | 2 seviyeli ayrıştırma; LH2 ve HL2 alt bantlarına gömme |
| Fourier dönüşümü (FFT) | Fark görüntüsünün spektrum analizi |
| Histogram işlemleri | Histogram karşılaştırması, χ² testi, histogram eşitleme saldırısı |
| Görüntü iyileştirme ve bozulma | Gürültü, ortalama/medyan filtre, keskinleştirme, gama, parlaklık, ölçekleme, JPEG |
| Görüntü kalitesi ölçütleri | PSNR, SSIM |

---

## 3. Yöntemler

### 3.1 Uzamsal alan: kenar-LSB (`h2_canny_mask.py`, `h4_embed.py`, `h5_extract.py`)

Bir pikselin değeri 0–255 arasındadır. En düşük biti (LSB) değiştirmek parlaklığı en fazla 1 değiştirir; göz bunu fark etmez. Kenar ve dokulu bölgeler zaten "hareketli" olduğu için buradaki değişiklikler daha da az belli olur.

1. **Ön-maskeleme:** Görüntünün son iki biti sıfırlanır (`pixel & 0xFC`).
2. **Gauss + uyarlanabilir Canny:** Eşikler görüntünün medyan parlaklığından hesaplanır.
3. **Morfolojik genişletme (3x3):** 1 piksel kalınlığındaki kenarlar kalınlaştırılır.
4. **Sobel + LBP puanı:** Kenar gücü ve doku karmaşıklığı yüksek pikseller önce kullanılır.
5. **Yüke göre 1 veya 2 bit**, **paroladan türetilen gezme sırası**.

**Neden ön-maskeleme?** Alıcının, verinin hangi piksellerde olduğunu bulmak için kenar haritasını yeniden çıkarması gerekir. Ama gömme pikselleri değiştirdiği için stego-görüntünün kenarları farklı çıkabilir (Lena'da IoU %93,27). Harita gömmenin dokunmadığı bitlerden çıkarıldığında gönderici ve alıcı birebir aynı haritayı bulur (IoU %100).

### 3.2 Frekans alanı: DCT-QIM ve DWT-QIM (`h4_frekans.py`)

- **8x8 blok DCT (JPEG ile aynı dönüşüm):** Her bloğun düşük-orta frekanslı 5 katsayısı (0,1), (1,0), (1,1), (0,2), (2,0) kullanılır. Düşük frekans görüntünün yapısını, yüksek frekans JPEG'in sildiği ince ayrıntıyı taşır; bu bant ikisinin arasındadır ve JPEG'in en ince nicelediği bölgedir (bkz. `sonuclar/frekans_dct_secimi.png`).
- **2 seviyeli Haar DWT:** Görüntü LL, LH, HL, HH alt bantlarına ayrılır; veri 2. seviyenin yatay ve dikey ayrıntı bantlarına (LH2, HL2) konur.
- **QIM (niceleme indeksi modülasyonu):** Katsayı, bit 0 ise Δ'nın katlarına, bit 1 ise Δ'nın katları + Δ/2'ye yuvarlanır (DCT'de Δ = 16, DWT'de Δ = 13). Alıcı katsayının hangi ızgaraya yakın olduğuna bakar; Δ/4'ten küçük bozulmalar biti değiştirmez.
- **Tekrar ve yumuşak karar:** Mesaj kısaldıkça her bit daha çok kez, görüntünün farklı yerlerine yazılır; alıcı kopyaların güven puanlarını toplar.
- **Renkli görüntüler:** RGB → YCbCr dönüşümü yapılır, veri yalnızca **Y (parlaklık)** kanalına gömülür. JPEG renk kanallarını alt örneklediği için Y kanalı sıkıştırmaya en dayanıklı kanaldır.

### 3.3 Özgün katkı: çift katmanlı hibrit gizleme ve işlenme tespiti (`h4_hibrit.py`)

Aynı görüntüye iki katman yazılır:

| Katman | Alan | Ne taşır | Özelliği |
|---|---|---|---|
| 1 | Frekans (DCT-QIM) | kısa mesaj | JPEG, gürültü, parlaklık/gama değişimine dayanıklı |
| 2 | Uzamsal (kenar-LSB) | uzun mesaj | yüksek kapasite, en küçük bozulmada kırılır |

Alıcı iki katmanın durumuna bakarak görüntü hakkında karar verir:

- Katman 2 okunuyor → **"Değiştirilmemiş"**
- Katman 2 bozuk, Katman 1 okunuyor → **"İşlenmiş (kısa mesaj kurtarıldı)"**
- İkisi de bozuk → **"Ağır işlenmiş veya parola yanlış"**

Böylece sistem hem yüksek kapasite hem dayanıklılık sağlar, hem de kırılgan katmanı bir "mühür" gibi kullanarak görüntünün sıkıştırılıp filtrelenip filtrelenmediğini söyler.

---

## 4. Kurulum

Python 3.10 veya üstü gerekir.

```bash
git clone https://github.com/ceren766/canny-lsb-steganography
cd canny-lsb-steganography
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Canlı demo: `python demo.py` (adım adım anlatım ve Mac kurulumu: `DEMO.md`).

## 5. Hızlı kullanım

```bash
# Uzamsal (yüksek kapasite, yalnızca PNG gibi kayıpsız formatlarda yaşar)
python stego.py gizle data/standart/baboon.png gizli.png "Merhaba" parolam
python stego.py coz gizli.png parolam

# DCT (renkli görüntüde de çalışır, JPEG Q≥75'e dayanır)
python stego.py gizle data/renkli/kodim23.png gizli_dct.png "Merhaba" parolam dct
python stego.py coz gizli_dct.png parolam dct

# Hibrit: kısa dayanıklı mesaj + uzun mesaj, ardından işlenme durumu
python stego.py hibrit data/standart/peppers.png hibrit.png "kısa mesaj" "uzun mesaj ..." parolam
python stego.py hibrit-coz hibrit.png parolam

# Her yöntemin kapasitesi
python stego.py kapasite data/standart/lena.png
```

## 6. Dosyalar

| Dosya | Hedef | Ne yapar |
|---|---|---|
| `h2_canny_mask.py` | H2 | Ön-maskeleme, Gauss, uyarlanabilir Canny, kenar IoU |
| `h3_aes_capacity.py` | H3 | AES-256-GCM paketleme, 32 bit uzunluk başlığı, bit dönüşümü, kapasite kontrolü |
| `h4_embed.py`, `h5_extract.py` | H4, H5 | Uzamsal kenar-LSB gömme ve çıkarma |
| `h4_frekans.py` | H4, H5 | YCbCr, blok DCT, Haar DWT, QIM gömme ve çıkarma |
| `h4_hibrit.py` | H4, H5 | Çift katmanlı gizleme ve işlenme tespiti |
| `h45_test.py` | H4–H5 | Tam tur, BER, yanlış parola, kapasite testleri |
| `h6_quality.py` | H6 | PSNR, SSIM, χ² (3 standart görüntü + 58 görüntü) |
| `h6_saldirilar.py` | H6 | 14 görüntü işleme işlemine dayanıklılık + renkli deney |
| `h6_frekans_analizi.py` | H6 | DCT bant seçimi, JPEG niceleme tablosu, fark görüntüsü FFT |
| `h6_dip_analysis.py` | H6 | Kenar dedektörleri, genişletme, histogram, bit düzlemi |
| `h6_rs_analysis.py` | H6 | RS istatistiksel analizi (uzamsal yöntemler) |
| `baselines.py`, `metrics.py` | H6 | Karşılaştırma yöntemleri ve ölçütler |
| `h6_steganalysis.py` | ek | LBP/ResNet50 + SVM/ELM deneyi (raporda kullanılmadı) |
| `rapor_gorseli.py`, `stego.py` | H7 | Rapor görseli, komut satırı aracı |
| `data/standart/` | – | USC-SIPI Lena, Baboon, Peppers (512x512 gri) |
| `data/test_seti/` | – | 58 kayıpsız gri görüntü (USC-SIPI misc 40 + Kodak 18) |
| `data/renkli/` | – | 18 renkli Kodak görüntüsü |
| `sonuclar/` | – | Tüm tablolar (CSV) ve görseller (PNG) |

### Tüm deneyleri yeniden üretmek

```bash
python h45_test.py             # H4-H5 testleri (~30 sn)
python h6_quality.py           # PSNR / SSIM / χ² (~1 dk)
python h6_saldirilar.py        # 14 işlem x 4 yöntem x 58 görüntü + renkli (~4 dk)
python h6_frekans_analizi.py   # DCT bant seçimi ve FFT
python h6_dip_analysis.py      # kenar dedektörleri, genişletme, histogram, bit düzlemi
python h6_rs_analysis.py       # RS analizi (~40 sn)
python rapor_gorseli.py        # rapor görseli
```

---

## 7. Sonuçlar

### 7.1 Doğruluk

58 görüntünün 58'inde uzamsal yöntemle gizlenen mesaj eksiksiz çözüldü (**BER = 0**); yanlış parola 58/58 reddedildi. DCT, DWT ve hibrit yöntemler de saldırı yokken mesajı kurtardı (hibrit katman 1: 53/54).

### 7.2 Kalite (aynı 64 baytlık mesaj, 54 görüntü)

| Yöntem | PSNR ort. (dB) | PSNR en düşük | SSIM ort. | SSIM en düşük | Kapasite (Lena) |
|---|---|---|---|---|---|
| Uzamsal kenar-LSB | 75,59 | 69,55 | 1,0000 | 1,0000 | 6468 bayt |
| DCT-QIM | 45,82 | 45,58 | 0,9898 | 0,9805 | 797 bayt |
| DWT-QIM | 45,48 | 45,12 | 0,9881 | 0,9769 | 1309 bayt |
| Hibrit | 45,75 | 45,45 | 0,9898 | 0,9803 | 797 + ~6400 bayt |

Uzamsal yöntem yalnızca gereken pikselleri değiştirdiği için çok yüksek PSNR verir. Frekans yöntemleri dayanıklılık için bütün katsayıları kullanır; PSNR yine de 45 dB hedefinin üstündedir. Uzamsal yöntem tam kapasitede de PSNR ≥ 49,1 dB, SSIM ≥ 0,9978 verir (58 görüntü).

**Renkli görüntüler (18 Kodak, Y kanalına DCT):** PSNR ort. 45,74 dB; mesaj kayıpsız, JPEG Q=90 ve JPEG Q=75 sonrasında 18/18 görüntüde kurtarıldı.

### 7.3 Dayanıklılık: 14 görüntü işleme işlemi (54 görüntü)

Mesajın eksiksiz kurtarıldığı görüntü oranı (%), tablo: `sonuclar/h6_saldirilar.csv`, görsel: `sonuclar/h6_saldirilar.png`. (Hibrit yöntemin 1000 baytlık uzun mesajı 4 düşük kenarlı görüntüye sığmadığı için karşılaştırma 54 görüntüde yapıldı.)

| İşlem | Uzamsal | DCT | DWT | Hibrit K1 |
|---|---|---|---|---|
| Saldırı yok | 100 | 100 | 100 | 98 |
| Gauss gürültüsü σ=2 | 0 | 96 | 85 | 91 |
| Tuz-biber %1 | 0 | 37 | **98** | 41 |
| Ortalama filtre 3x3 | 0 | 11 | 0 | 11 |
| Gauss bulanıklaştırma σ=0,8 | 0 | 28 | 0 | 24 |
| Medyan filtre 3x3 | 0 | 20 | 0 | 19 |
| Keskinleştirme | 0 | 46 | 30 | 50 |
| Histogram eşitleme | 0 | 0 | 0 | 0 |
| Gama 0,9 | 0 | 83 | 94 | 81 |
| Parlaklık +10 | 0 | 96 | 96 | 96 |
| JPEG Q=90 | 0 | 98 | 98 | 98 |
| JPEG Q=75 | 0 | **98** | 19 | 98 |
| JPEG Q=50 | 0 | 6 | 0 | 13 |
| Ölçekleme %50 ve geri | 0 | 56 | 61 | 59 |

**Yorumlar (ders konularıyla):**
- **Uzamsal LSB** en küçük işlemde bile yok oluyor: her işlem en düşük bitleri yeniden yazıyor.
- **DCT JPEG'e dayanıklı**, çünkü JPEG de aynı 8x8 DCT'yi kullanır ve veri, JPEG'in en ince nicelediği katsayılardadır. DWT'nin bant yapısı JPEG bloklarıyla örtüşmediği için Q=75'te düşüyor.
- **DWT tuz-biber gürültüsüne dayanıklı** (%98): 2. seviye katsayılar 4x4 piksel bölgeyi temsil eder; tek bir bozuk piksel katsayıyı az etkiler. DCT'de bozuk piksel bütün 8x8 bloğun katsayılarına yayılır.
- **Alçak geçiren filtreler** (ortalama, Gauss, medyan) DCT/DWT'de verinin bulunduğu frekansları da zayıflattığı için her iki yöntemi de büyük ölçüde bozuyor.
- **Histogram eşitleme** doğrusal olmayan bir gri düzey dönüşümüdür; katsayıları Δ'dan çok büyük oranda değiştirdiği için tüm yöntemleri bozuyor.
- **Parlaklık +10** yalnızca DC katsayısını değiştirir; AC katsayılarındaki veri korunur (%96).
- **Hibrit işlenme tespiti:** 14 işlemin hepsinde ve 54 görüntünün hepsinde doğru karar (%100); saldırı yokken hiç yanlış alarm yok.

### 7.4 Frekans bandı seçimi (Δ = 16, 3 standart görüntü)

| Bant | PSNR | JPEG 90 | JPEG 75 | JPEG 60 | JPEG 50 |
|---|---|---|---|---|---|
| Düşük-orta (seçilen) | 45,7 dB | 3/3 | 3/3 | **3/3** | 0/3 |
| Orta | 46,7 dB | 3/3 | 3/3 | 0/3 | 0/3 |

Düşük-orta bant 1 dB daha düşük PSNR'a karşılık JPEG Q=60'ta da ayakta kalıyor.

### 7.5 Uzamsal alan analizleri

- **Kenar dedektörleri (Lena):** Ön-maskesiz IoU: Sobel %98,29, Prewitt %97,83, LoG %91,88, Canny %93,27; ön-maskeli hepsi %100.
- **Genişletme (Lena):** 1x1 → 0,063 bpp / 60,1 dB; 3x3 → 0,199 / 55,2; 7x7 → 0,373 / 52,4.
- **Kapasite (58 görüntü):** medyan 0,208 bpp; 53/58 görüntüde ≥ 0,05 bpp.
- **RS istatistiksel analizi (58 görüntü, 0,10 bpp):** AUC sıralı LSB 0,865, rastgele LSB 0,852, kenar-LSB **0,656** (0,5 = ayırt edilemez). Kenar ve doku bölgelerine gömmek istatistiksel izi azaltıyor.
- **Histogram ve bit düzlemi:** Tam kapasitede Lena'da piksellerin %8,3'ü değişti, en büyük fark 3 gri düzey; değişiklik yalnızca bit-0 ve bit-1 düzlemlerinde.

---

## 8. Sınırlılıklar

- Histogram eşitleme, alçak geçiren filtreler ve JPEG Q=50 frekans yöntemlerini de bozuyor.
- DWT'de en düşük SSIM 0,977 (hedef 0,98; ortalama 0,988).
- χ² histogram testi, uzamsal yöntemde tam kapasitede 24/58 görüntüde geçiyor (seyrek histogramlı ve büyük görüntüler).
- 5/58 düşük kenarlı görüntüde uzamsal kapasite 0,05 bpp'nin altında.

## 9. Gelecek çalışmalar

- Filtre ve histogram işlemlerine karşı hata düzeltme kodları (ör. Reed-Solomon) ve histogram eşitlemeye dayanıklı oran tabanlı gömme.
- Katsayı gücünü bloğun dokusuna göre ayarlayan algısal maskeleme.
- Hibrit yapının işlenen bölgeyi de gösteren blok bazlı bir kurcalama haritasına genişletilmesi.

## 10. Kaynaklar

- [4] Islam, Modi, Gupta (2014); [5] Bassil (2012); [6] Jan vd. (2023); [7] Marwah vd. (2024); [8] Singh vd. (2025) – Öneri Formu Tablo 4.1
- [9] Canny, J. (1986). A computational approach to edge detection. IEEE TPAMI.
- [10] Westfeld, A., Pfitzmann, A. (2000). Attacks on steganographic systems.
- [11] NIST FIPS 197 – Advanced Encryption Standard.
- [12] Wang, Z. vd. (2004). Image quality assessment: from error visibility to structural similarity.
- Chen, B., Wornell, G. W. (2001). Quantization index modulation. IEEE Trans. Information Theory.
- Wallace, G. K. (1992). The JPEG still picture compression standard. IEEE Trans. Consumer Electronics.
- Mallat, S. (1989). A theory for multiresolution signal decomposition: the wavelet representation. IEEE TPAMI.
- Fridrich, J., Goljan, M., Du, R. (2001). Reliable detection of LSB steganography in color and grayscale images.
- Ojala, T. vd. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI.
- Gonzalez, R. C., Woods, R. E. Digital Image Processing (4. baskı). Pearson.
- USC-SIPI Image Database ("misc"); Kodak Lossless True Color Image Suite.
