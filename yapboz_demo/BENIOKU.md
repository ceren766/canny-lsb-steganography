# Yapboz Demosu: 6 Parçalı Gizli Mesaj + U-Net

Eski projenin hiçbir dosyası değiştirilmez. Bu klasör projenin içine konur ve mevcut
Canny + LSB (`h4_embed.py`, `h5_extract.py`) ve AES-256-GCM (`h3_aes_capacity.py`)
kodunu olduğu gibi kullanır.

## Senaryo

Mesaj gizlenmiş görüntü 6 parçaya bölünür, her kullanıcıya bir parça verilir, parçalar tek
bir alıcıda toplanır.

- **Senaryo 1 (6 parça geldi):** Alıcı yapbozu kendisi çözer. Dizilim doğruysa mesaj görünür.
- **Senaryo 2 (5 parça geldi, biri unuttu):** U-Net devreye girer. Parçaları yerleştirir ve
  eksik parçanın yerini doldurarak görüntüyü kurtarır. Mesaj yine okunur.

## Nasıl çalışıyor?

1. Mesaj bir kez AES-256-GCM ile şifrelenir. Şifreli paket 5 veri parçasına bölünür,
   6. parça bu 5'inin XOR'udur (parite, RAID-5 mantığı). Böylece herhangi 5 parça yeter.
2. Görüntü 2x3 = 6 parçaya bölünür. Her parçaya **kendi Canny kenar haritasıyla** mevcut
   LSB yöntemi uygulanır. Parola konuma bağlıdır (`parola|parcaK`): bir parça yanlış yere
   konursa okunamaz. Bu yüzden mesaj ancak doğru dizilimle çıkar.
3. **KenarNet (U-Net):** Bir parçanın sağ kenarındaki 32 sütunu görüp komşusunun ilk
   sütunlarını tahmin eder. Tahmin ile aday komşunun gerçek kenarı arasındaki fark, iki
   parçanın uyumsuzluk puanıdır (dikey komşuluk için parçalar 90° döndürülür).
   5 parça için 6 boş konum x 120 sıralama = 720 dizilim puanlanır.
4. En iyi dizilimler sırayla AES-GCM ile doğrulanır; ilk geçen kabul edilir.
5. **DoldurNet (U-Net) + doku yamaları:** U-Net eksik hücrenin genel yapısını tahmin eder;
   ince doku, alınan 5 parçadan kopyalanan yamalarla eklenir (image quilting, `doku_yama.py`).
   Not: Doldurulan pikseller gizli veriyi geri getiremez (LSB'ler tahmin edilemez);
   eksik parçanın verisini XOR paritesi sağlar.

İki model de kendi kendine denetimli eğitilir (etiket gerekmez), `data/test_seti`'teki 58
kayıpsız görüntünün hepsiyle (Lena, Peppers, Baboon dahil). DoldurNet'in kaybı: L1 + kenar
(Sobel gradyan) kaybı + algısal kayıp + doku (Gram matrisi) kaybı; algısal/doku kaybı için
eğitilmiş KenarNet'in kodlayıcısı donmuş öznitelik çıkarıcı olarak kullanılır.
Demo görüntüsü `palmiye.png` (kendi fotoğrafım, 3024x4032'den kırpılıp 768x1024'e
küçültüldü) eğitimde **yoktur**; testler onunla yapılır. Ağırlıklar `modeller/` klasöründedir.

## Test sonuçları (palmiye.png, eğitimde yok)

| Ölçüm | Sonuç |
|---|---|
| Mesaj okuma (6 eksik-parça durumu) | 6/6 |
| KenarNet doğru dizilim 1. sırada (6 parça + 6 eksik-parça durumu) | 7/7 |
| Dolgu SSIM ort. (6 durum): ilk model (yalnız L1) → yeni model | 0,299 → 0,305 |
| Dolgu PSNR ort.: ilk model → yeni model | 13,1 dB → 14,4 dB |
| Karşılaştırma: OpenCV Telea dolgusu | SSIM 0,299, PSNR 13,6 dB |
| Keskinlik (Sobel gradyanı / gerçek parça): yalnız U-Net → U-Net + doku yamaları | 0,06 → 0,77 |
| U-Net + doku yamaları: PSNR / SSIM | 13,8 dB / 0,184 |

Yalnız U-Net dolgusu genel parlaklığı ve yapıyı tamamlar ama bulanıktır. Daha yüksek
çözünürlük (256x192), daha uzun eğitim ve çekişmeli (GAN) kayıp denendi; keskinlik en fazla
0,14'e çıktı. Doku yamaları netliği gerçek parçaya yaklaştırır, ancak ayrıntı tahmin edildiği
için gerçeğiyle örtüşmez (PSNR/SSIM düşer). Bir parça görüntünün 1/6'sıdır; gerçek içerik geri
gelmez. Gizli veri dolgudan değil XOR yedeğinden gelir.

## Mac'te çalıştırma

Proje klasöründe (`canny-lsb-steganography`), sanal ortam açıkken:

```bash
pip install -r yapboz_demo/requirements.txt   # bir kez (torch, matplotlib)
python yapboz_demo/hazirla.py           # göm + 6 parçaya böl + karıştır; gömme adımları penceresi açılır
python yapboz_demo/senaryo1_yapboz.py   # 6 parça: yapbozu sen çöz
python yapboz_demo/senaryo2_unet.py     # 6 parça görünür, göndermeyeni tıkla: U-Net adım adım çözer
python yapboz_demo/senaryo2_unet.py --eksik 4   # seçim ekranı olmadan: kullanici_4 göndermedi
```

Senaryo 1 penceresi: bir parçaya tıkla, sonra yer değiştireceği parçaya tıkla, en sonda
"Kontrol et". Pencere açılmazsa `--terminal` ile sırayı yazarak da çözebilirsin.

Kendi görselin ve mesajın için:
`python yapboz_demo/hazirla.py --gorsel resim.png --mesaj "mesajım" --parola sifrem`
(sonraki komutlara da `--parola sifrem` ekle).

Senaryo 2'de her adım öne gelen ayrı bir pencerede açılır: üstte adımın açıklaması, altında görseli. Bir tuşa bas ya da tıkla, sonraki adım açılır; `f` tam ekran. Mesaj en son adımda görünür.

Modelleri yeniden eğitmek istersen (isteğe bağlı, 4 çekirdekli CPU'da yaklaşık 25 dk):
`python yapboz_demo/egit.py`

## Dosyalar

| Dosya | Görevi |
|---|---|
| `hazirla.py` | Gönderici: gömme, bölme, karıştırma |
| `senaryo1_yapboz.py` | 6 parça, elle yapboz |
| `senaryo2_unet.py` | 5 parça, U-Net yerleştirme + doldurma |
| `ortak.py` | Parite, parça bazlı gömme/çıkarma, dizilim arama |
| `unet_model.py` | U-Net mimarisi, kenar uyumu, doldurma |
| `egit.py` | Modellerin eğitimi |
| `cikti/` | Üretilen görseller; `cevap_anahtari.json` sadece sunum içindir |
