import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def get_adaptive_canny_mask(gray_image: np.ndarray, sigma: float = 0.33):
    """
    1. LSB Ön-Maskeleme (pixel & 0xFE) ile en az anlamlı bitleri sıfırlar.
    2. Gauss filtresi ile gürültüyü yumuşatır.
    3. Görüntü parlaklık medyanına göre uyarlanabilir alt/üst eşiklerle Canny kenar haritası çıkarır.
    """
    # Adım 1: LSB Ön-Maskeleme (Gönderici ve Alıcı senkronizasyonu için kritik adım)
    lsb_masked = np.bitwise_and(gray_image, 0xFE)

    # Adım 2: Gauss Yumuşatma
    blurred = cv2.GaussianBlur(lsb_masked, (5, 5), 0)

    # Adım 3: Medyan Tabanlı Uyarlanabilir Eşikleme
    median_val = float(np.median(blurred))
    if median_val < 15:
        median_val = 117.0  # Düşük kontrastlı/koyu görüntüler için güvenli taban medyan

    lower = int(max(0, (1.0 - sigma) * median_val))
    upper = int(min(255, (1.0 + sigma) * median_val))

    # Canny Kenar Çıkarımı
    edges = cv2.Canny(blurred, lower, upper)
    return edges, (lower, upper)


def verify_h2_consistency(image_path: str = "test_goruntu.png"):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_img_path = os.path.join(base_dir, image_path)
    output_evidence_path = os.path.join(base_dir, "h2_kanit_gorseli.png")

    # Gri tonlamalı standart test görüntüsü oluştur (veya varsa diskten oku)
    gray = cv2.imread(full_img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        # Zengin dokulu 512x512 standart gri tonlamalı test görüntüsü üret
        x = np.linspace(0, 255, 512, dtype=np.uint8)
        gray = np.tile(x, (512, 1))
        cv2.circle(gray, (256, 256), 140, 210, -1)
        cv2.circle(gray, (256, 256), 90, 60, 4)
        cv2.rectangle(gray, (70, 70), (210, 210), 240, 3)
        cv2.rectangle(gray, (300, 300), (450, 450), 30, -1)
        cv2.putText(gray, "CANNY + LSB TEST", (125, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 255, 2)

    # 1. Orijinal görüntüden kenar haritası çıkar
    edges_original, thresholds = get_adaptive_canny_mask(gray)

    # 2. Simülasyon: Tüm piksellerin LSB bitlerini rastgele değiştir (Veri gömme simülasyonu)
    rng = np.random.default_rng(42)
    random_lsb_bits = rng.integers(0, 2, size=gray.shape, dtype=np.uint8)
    simulated_stego = np.bitwise_or(np.bitwise_and(gray, 0xFE), random_lsb_bits)

    # 3. LSB bitleri değişmiş stego-görüntüden tekrar kenar haritası çıkar
    edges_stego, _ = get_adaptive_canny_mask(simulated_stego)

    # 4. İki kenar haritasının %100 özdeş olduğunu doğrula
    match_ratio = np.mean(edges_original == edges_stego) * 100
    edge_pixel_count = int(np.sum(edges_original > 0))
    capacity_bpp = edge_pixel_count / (gray.shape[0] * gray.shape[1])

    print("-" * 55)
    print(f"Uyarlanabilir Canny Eşikleri : Alt={thresholds[0]}, Üst={thresholds[1]}")
    print(f"Tespit Edilen Kenar Pikseli  : {edge_pixel_count} piksel")
    print(f"Teorik Maksimum Kapasite     : {capacity_bpp:.4f} bpp")
    print(f"Kenar Haritası Eşleşme Oranı : %{match_ratio:.2f}")
    print("-" * 55)

    # Raporun 'Kanıtlar / Ekler' bölümü için yan yana görsel oluştur
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("1. Orijinal Taşıyıcı Görüntü")
    axes[0].axis("off")

    axes[1].imshow(edges_original, cmap="gray")
    axes[1].set_title(f"2. Orijinal Canny Maskesi\n(Eşikler: {thresholds[0]}-{thresholds[1]})")
    axes[1].axis("off")

    axes[2].imshow(edges_stego, cmap="gray")
    axes[2].set_title(f"3. LSB Değişimi Sonrası Maske\n(Eşleşme: %{match_ratio:.2f})")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_evidence_path, dpi=200)
    print(f"Kanıt görseli başarıyla kaydedildi:\n{output_evidence_path}")


if __name__ == "__main__":
    verify_h2_consistency()