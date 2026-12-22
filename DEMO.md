# Canlı Demo Kılavuzu (Sunum)

Hoca "projeni çalıştır, göster" dediğinde Terminal'de tek komut yeter: `python demo.py`. Demo yaklaşık **3 dakika** sürer, her adımda Enter'a basarak ilerlersiniz.

---

## 1. Sunumdan ÖNCE (evde, bir kez) – Mac kurulumu

1. **Terminal'i açın:** Cmd + Boşluk → "Terminal" yazın → Enter.
2. **Python 3 var mı bakın:**
   ```
   python3 --version
   ```
   `Python 3.10` veya üstü yazmalı. Yoksa https://www.python.org/downloads/macos/ adresinden yükleyin (ya da `xcode-select --install` isteyen pencere çıkarsa "Yükle"ye basın).
3. **Projeyi indirin:**
   ```
   cd ~/Desktop
   git clone https://github.com/ceren766/canny-lsb-steganography
   cd canny-lsb-steganography
   ```
   (Git yoksa: GitHub sayfasında yeşil **Code** → **Download ZIP**, Masaüstüne çıkarın, sonra `cd ~/Desktop/canny-lsb-steganography-main`.)
4. **Sanal ortam kurun ve kütüphaneleri yükleyin** (internet gerekir, 2-3 dakika):
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   Satır başında `(.venv)` görünüyorsa ortam açık demektir.
5. **Prova:**
   ```
   python demo.py --hizli
   ```
   Her adımda bir pencere açılır; pencereyi kapattıkça (kırmızı düğme veya Cmd + W) demo ilerler. Sonuna kadar hatasız gitmeli.

**Sunum günü** (internet gerekmez):
```
cd ~/Desktop/canny-lsb-steganography
source .venv/bin/activate
python demo.py
```

> İpucu: Sunumdan önce Terminal'in yazı boyutunu büyütün (Cmd + +), arka planda açık pencereleri kapatın.

---

## 2. Sunumda – adım adım ne olur, ne söylersiniz

Komut: `python demo.py`

| Adım | Ekranda ne var | Söyleyeceğiniz (özet) |
|---|---|---|
| **1** | 4 görsel: örtü görüntü, Gauss filtresi, Canny + genişletme, gömme haritası | "Görüntünün son iki bitini sıfırlıyorum, Gauss ile yumuşatıp eşikleri medyandan hesaplanan uyarlanabilir Canny uyguluyorum. İnce kenarları 3x3 morfolojik genişletmeyle kalınlaştırıyorum; Sobel gradyanı ve LBP dokusuyla puanlıyorum. Beyaz pikseller 2 bit, gri olanlar 1 bit taşıyor. Son iki biti sıfırladığım için alıcı aynı haritayı bulabiliyor." |
| **2** | Konsolda iki mesaj | "İki katman gizliyorum: kısa mesajı 8x8 blok DCT'nin düşük-orta frekans katsayılarına, yani JPEG'in kullandığı dönüşüme; uzun mesajı kenar piksellerine. Mesajlar önce AES-256 ile şifreleniyor." |
| **3** | Orijinal, stego, fark ×20, farkın FFT'si | "Gözle fark yok: PSNR ≈ 45,7 dB, SSIM ≈ 0,989. Fark görüntüsü gürültü gibi. FFT'de enerji merkeze yakın düşük-orta frekanslarda toplanıyor, çünkü veriyi oraya koydum." |
| **4** | Karar: **Değiştirilmemiş**, iki mesaj da okundu | "Alıcı aynı parolayla iki mesajı da eksiksiz okuyor. Uzun katman okunduğu için görüntünün değişmediğini söylüyor." |
| **5** | JPEG Q=75 → Karar: **İşlenmiş**, kısa mesaj kurtarıldı | "Görüntüyü WhatsApp gibi JPEG ile sıkıştırdım. LSB katmanı yok oldu ama DCT katmanı ayakta, çünkü JPEG de aynı 8x8 DCT'yi kullanıyor ve veri JPEG'in en ince nicelediği katsayılarda. Sistem ayrıca görüntünün işlendiğini fark etti. Projenin özgün katkısı bu çift katman." |
| **6** | Histogram eşitleme → **Ağır işlenmiş** | "Histogram eşitleme doğrusal olmayan bir dönüşüm; katsayıları çok değiştirdiği için iki katman da bozuluyor. Bu, raporda yazdığım sınırlılık." |
| **7** | Yanlış parola → okunamadı | "Parola yanlışsa piksellerin gezme sırası ve şifre anahtarı farklı olduğu için hiçbir şey okunamıyor." |

Bittiğinde tüm görseller `demo_cikti/` klasöründedir (`open demo_cikti` ile Finder'da açılır).

---

## 3. Hocanın sorabileceği sorular

**"Kendi seçtiğim bir görüntüyle dene."**
```
python demo.py --goruntu ~/Desktop/resim.jpg
```
(Dosyayı Finder'dan Terminal penceresine sürükleyip bırakırsanız yolu kendisi yazar.) Görüntü gri tona çevrilir. Çok düz ve kenarsız bir görüntüde uzun mesaj sığmayabilir; o zaman "kapasite" hatası verir. Bunun için `python stego.py kapasite resim.jpg` ile önce kapasiteye bakılabilir.

**"Renkli görüntüde çalışıyor mu?"**
```
python stego.py gizle data/renkli/kodim23.png renkli.png "Merhaba hocam" parola dct
python stego.py coz renkli.png parola dct
```
"Renkli görüntüyü YCbCr'ye çevirip yalnızca Y (parlaklık) kanalına gömüyorum; JPEG renk kanallarını alt örneklediği için en dayanıklı kanal bu."

**"JPEG'e dayanıklılığı göster."** Adım 5 bunu gösterir. Elle denemek için stego-görüntüyü Önizleme (Preview) ile açıp Dosya → Dışa Aktar → JPEG olarak kaydedin ve `python stego.py coz dosya.jpg parola dct` ile okuyun (kalite kaydırıcısı orta-yüksekte olmalı).

**"Neden bu DCT katsayıları?"** `sonuclar/frekans_dct_secimi.png`: "JPEG Q=75 niceleme tablosunda en küçük adımlar sol üstte. DC'ye dokunmadım, çünkü parlaklık değişimi göze çarpar; yüksek frekansları JPEG siliyor. Seçtiğim bant JPEG Q=60'ta da okunuyor, orta bant okunamıyor."

**"Neden DWT JPEG'de kötü?"** "JPEG 8x8 DCT bloklarıyla çalışıyor; Haar dalgacık bantları bu bloklarla örtüşmediği için niceleme hatası verinin olduğu katsayılara doğrudan düşüyor. Buna karşılık DWT tuz-biber gürültüsünde %98 ile en iyisi, çünkü 2. seviye katsayı 4x4'lük bölgenin ortalaması gibi davranıyor."

**"Tüm sonuçlar nerede?"** `sonuclar/h6_saldirilar.png` (14 işlem x 4 yöntem ısı haritası), `KILAVUZ.md` bölüm 7.

---

## 4. Bir şey ters giderse

| Sorun | Çözüm |
|---|---|
| `command not found: python` | Ortam açık değil: `source .venv/bin/activate` yazın (ya da `python3 demo.py` kullanın). |
| `ModuleNotFoundError` | Ortamı açıp `pip install -r requirements.txt` komutunu proje klasöründe tekrar çalıştırın. |
| `error: externally-managed-environment` | Sanal ortam kurulmadan pip çalıştırılmış: 4. adımdaki `python3 -m venv .venv` ve `source .venv/bin/activate` komutlarını uygulayın. |
| Pencere açılmıyor / Dock'ta zıplayan Python simgesi | Dock'taki Python simgesine tıklayın; olmazsa `python demo.py --pencere-yok` ile çalıştırıp `open demo_cikti` ile görselleri gösterin. |
| Bilgisayar tamamen çalışmıyor | Hazır görseller depoda: `sonuclar/demo/` (aynı demonun önceden alınmış çıktıları). |

---

## 5. Ek: 6 parçalı yapboz demosu (U-Net)

Görüntü: `yapboz_demo/palmiye.png` (kendi fotoğrafım, 768x1024). Mesaj: "Samsun Universitesi YZM209 - yapboz demosu", parola: `yapboz-6`.

**Kurulum (bir kez):** `pip install -r yapboz_demo/requirements.txt` (PyTorch ekler; eğitilmiş modeller depoda hazır, eğitim gerekmez).

| Adım | Komut | Ekranda ne var | Söyleyeceğiniz (özet) |
|---|---|---|---|
| **1** | `python yapboz_demo/hazirla.py` | Konsolda PSNR; ardından "Gönderici: Canny + LSB gömme adımları" penceresi: LSB ön-maskeleme, Gauss, Canny, gömme haritası, değişen pikseller ve parça başına eşik/harita/bit tablosu (kapatmak için tuş ya da tıklama; `--pencere-yok` ile atlanır) | "Mesajı şifreleyip 5 parçaya böldüm, 6. parça bunların XOR'u yani yedeği. Görüntüyü 6 parçaya böldüm ve her parçaya kendi Canny haritasıyla LSB gömdüm. Parola parçanın konumuna bağlı; parçaları karıştırıp 6 kişiye dağıttım." |
| **2** | `python yapboz_demo/senaryo1_yapboz.py` | 6 karışık parça; tıklayarak yer değiştirme, "Kontrol et" | "Altı kişinin hepsi parçasını gönderdi, yapbozu ben çözüyorum. Yanlış dizilimde AES doğrulaması geçmiyor, mesaj çıkmıyor; doğru dizilimde mesaj görünüyor." |
| **3** | `python yapboz_demo/senaryo2_unet.py` | Önce 6 parça görünür, hoca göndermeyecek kullanıcının parçasına tıklar; sonra 7 adım; her adım öne gelen ayrı bir pencerede açılır (üstte açıklama, altta görsel), bir tuşa basınca ya da tıklayınca sonraki adım; `f` tam ekran | aşağıdaki tablo |

Senaryo 2 adımları:

| Adım | Ekranda ne var | Söyleyeceğiniz (özet) |
|---|---|---|
| Başlangıç | 6 kullanıcının karışık parçaları; tıklanan parça kırmızı X ve "GÖNDERMEDİ" ile işaretlenir | "Hocam, hangi kullanıcı parçasını göndermesin? Siz seçin." |
| 1 | Gelen 5 parça, seçilen kullanıcı GÖNDERMEDİ | "Bir kişi parçasını göndermeyi unuttu. Parçaların yeri de bilinmiyor." |
| 2 | U şeması (gerçek modelden çizilir: katman boyutları, parametreler, atlamalı bağlantılar) ve bu girdinin ara katman özellik haritaları | "Kullandığım U-Net bu: kodlayıcı görüntüyü küçültüp özellik çıkarıyor, çözücü büyütüyor, atlamalı bağlantılar ayrıntıyı taşıyor. Alttaki haritalar şu an seçtiğiniz girdiden hesaplandı. Kod: `yapboz_demo/unet_model.py`, `class UNet` satır 38-61." |
| 3 | Kenarın yakın görüntüsü: U-Net'in tahmini, gerçek komşu ve yanlış aday yan yana; hata haritaları, parametre sayısı ve çıkarım süresi | "KenarNet bir U-Net: parçanın kenarına bakıp yanına gelecek görüntüyü tahmin ediyor. Tahmine en yakın kenar gerçek komşu." |
| 4 | Yatay/dikey uyumsuzluk tabloları, en iyi dizilimler | "Boş yuva için 6, parçalar için 120 sıra: 720 dizilimi puanladım, en uyumlusu en üstte." |
| 5 | Parçalar yerinde, AES-GCM: GEÇTİ | "Her parçayı bulunduğu konumun parolasıyla okuyorum. Dizilim yanlış olsaydı AES etiketi tutmazdı." |
| 6 | Maske, U-Net girdisi, U-Net çıktısı, yalnız U-Net ile birleşim (bulanık), doku yamalı sonuç | "DoldurNet ikinci bir U-Net; boş hücrenin genel yapısını tahmin ediyor ama tek başına bulanık kalıyor. İnce dokuyu elimdeki 5 parçadan yamalarla ekliyorum (image quilting). Bu görsel kurtarma; gizli veriyi pariteden alıyorum, çünkü LSB'ler tahmin edilemez." |
| 7 | Gizli mesaj | "Beş parçayla mesaj okundu." |

`--eksik` verilmezse program başta 6 parçayı bir pencerede gösterir; hoca bir parçaya tıklar (ya da 1-6 tuşuna basar), parça "GÖNDERMEDİ" diye işaretlenir ve akış başlar. Böylece hocaya seçtirip her şeyin o anda hesaplandığını gösterebilirsiniz (Adım 3 ve 6'da U-Net'in çıkarım süresi ekrana yazılır). Seçim ekranı `2_adim0_secim.png`, adım görselleri `2_adim1..7.png` olarak `yapboz_demo/cikti/` klasörüne kaydedilir. `--eksik 4` ile seçim ekranı atlanır. Pencere açılmazsa `--otomatik` ile beklemeden çalışır ve yalnızca görselleri kaydeder.
