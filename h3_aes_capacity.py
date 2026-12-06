"""
H3: Gizlenecek verinin AES-256 ile şifrelenmesi, ikili (binary) düzene
çevrilmesi ve kenar piksel kapasite kontrolü.

Paket yapısı (gömülecek bayt dizisi):

    [ 4 bayt uzunluk başlığı ][ 16 bayt salt ][ 12 bayt nonce ][ 16 bayt etiket ][ şifreli metin ]
      big-endian, uint32       PBKDF2 için     AES-GCM için     GCM doğrulama

- Anahtar, paroladan PBKDF2-HMAC-SHA256 (200 000 tekrar) ile 32 bayt (256 bit) olarak türetilir.
- AES-256-GCM hem gizlilik hem bütünlük sağlar: parola yanlışsa ya da
  tek bir bit bile bozulmuşsa deşifreleme hata verir.
- 32 bitlik uzunluk başlığı, alıcının kenar piksellerinden kaç bit okuması
  gerektiğini bilmesini sağlar (H5 - Extraction aşamasında kullanılacak).
- Kapasite: kenar pikseli başına 1 LSB biti gömülür.
"""

import os
import struct

import numpy as np
from Crypto.Cipher import AES
from Crypto.Hash import SHA256
from Crypto.Protocol.KDF import PBKDF2
from Crypto.Random import get_random_bytes

SALT_LEN = 16
NONCE_LEN = 12
TAG_LEN = 16
KEY_LEN = 32            # 256 bit
PBKDF2_ITER = 200_000
HEADER_LEN = 4          # 32 bitlik uzunluk başlığı
OVERHEAD = HEADER_LEN + SALT_LEN + NONCE_LEN + TAG_LEN   # 48 bayt


class CapacityError(ValueError):
    """Gömülecek bit sayısı kenar piksel kapasitesini aştığında fırlatılır."""


# ---------------------------------------------------------------------------
# 1) AES-256-GCM şifreleme / deşifreleme
# ---------------------------------------------------------------------------
def derive_key(password: str, salt: bytes) -> bytes:
    return PBKDF2(password.encode("utf-8"), salt, dkLen=KEY_LEN,
                  count=PBKDF2_ITER, hmac_hash_module=SHA256)


def encrypt_message(plaintext: bytes, password: str) -> bytes:
    """Düz metni şifreler; salt + nonce + etiket + şifreli metin döndürür."""
    salt = get_random_bytes(SALT_LEN)
    nonce = get_random_bytes(NONCE_LEN)
    cipher = AES.new(derive_key(password, salt), AES.MODE_GCM, nonce=nonce)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext)
    return salt + nonce + tag + ciphertext


def decrypt_message(packet: bytes, password: str) -> bytes:
    """encrypt_message çıktısını çözer. Parola yanlışsa / veri bozuksa ValueError."""
    salt = packet[:SALT_LEN]
    nonce = packet[SALT_LEN:SALT_LEN + NONCE_LEN]
    tag = packet[SALT_LEN + NONCE_LEN:SALT_LEN + NONCE_LEN + TAG_LEN]
    ciphertext = packet[SALT_LEN + NONCE_LEN + TAG_LEN:]
    cipher = AES.new(derive_key(password, salt), AES.MODE_GCM, nonce=nonce)
    return cipher.decrypt_and_verify(ciphertext, tag)


# ---------------------------------------------------------------------------
# 2) Uzunluk başlığı ve ikili (binary) dönüşüm
# ---------------------------------------------------------------------------
def build_payload(packet: bytes) -> bytes:
    """Şifreli paketin önüne 32 bitlik (big-endian) uzunluk başlığı ekler."""
    if len(packet) > 0xFFFFFFFF:
        raise ValueError("Paket 32 bitlik başlıkla gösterilemeyecek kadar büyük.")
    return struct.pack(">I", len(packet)) + packet


def parse_payload(payload: bytes) -> bytes:
    """build_payload'un tersi: başlığı okuyup şifreli paketi döndürür."""
    (length,) = struct.unpack(">I", payload[:HEADER_LEN])
    packet = payload[HEADER_LEN:HEADER_LEN + length]
    if len(packet) != length:
        raise ValueError("Yük, başlıkta belirtilen uzunluktan kısa.")
    return packet


def bytes_to_bits(data: bytes) -> np.ndarray:
    """Bayt dizisini 0/1 değerli uint8 bit dizisine çevirir (MSB önce)."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """bytes_to_bits'in tersi. Bit sayısı 8'in katı olmalıdır."""
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.size % 8:
        raise ValueError("Bit sayısı 8'in katı değil.")
    return np.packbits(bits).tobytes()


# ---------------------------------------------------------------------------
# 3) Kenar piksel kapasite kontrolü
# ---------------------------------------------------------------------------
def edge_capacity_bits(edges: np.ndarray) -> int:
    """Kenar pikseli başına 1 LSB -> kapasite (bit)."""
    return int(np.count_nonzero(edges))


def max_message_bytes(edges: np.ndarray) -> int:
    """Bu kenar haritasına gömülebilecek en uzun düz metin (bayt)."""
    return max(0, edge_capacity_bits(edges) // 8 - OVERHEAD)


def check_capacity(edges: np.ndarray, n_bits: int) -> dict:
    """Kapasite yeterliyse özet döndürür, değilse CapacityError fırlatır."""
    capacity = edge_capacity_bits(edges)
    info = {
        "kenar_piksel": capacity,
        "gerekli_bit": int(n_bits),
        "kullanim_orani": (n_bits / capacity * 100) if capacity else float("inf"),
        "bpp": capacity / edges.size,
    }
    if n_bits > capacity:
        raise CapacityError(
            f"Kapasite aşıldı: {n_bits} bit gerekli, yalnızca {capacity} kenar pikseli var "
            f"(en fazla {max_message_bytes(edges)} bayt düz metin gömülebilir)."
        )
    return info


def prepare_bits(plaintext: bytes, password: str, edges: np.ndarray):
    """Şifrele -> başlık ekle -> bitlere çevir -> kapasiteyi kontrol et."""
    payload = build_payload(encrypt_message(plaintext, password))
    bits = bytes_to_bits(payload)
    info = check_capacity(edges, bits.size)
    return bits, info


# ---------------------------------------------------------------------------
# Doğrulama testleri
# ---------------------------------------------------------------------------
def _test_image() -> np.ndarray:
    """h2_canny_mask.py ile aynı 512x512 sentetik test görüntüsü."""
    import cv2
    x = np.linspace(0, 255, 512, dtype=np.uint8)
    gray = np.tile(x, (512, 1))
    cv2.circle(gray, (256, 256), 140, 210, -1)
    cv2.circle(gray, (256, 256), 90, 60, 4)
    cv2.rectangle(gray, (70, 70), (210, 210), 240, 3)
    cv2.rectangle(gray, (300, 300), (450, 450), 30, -1)
    cv2.putText(gray, "CANNY + LSB TEST", (125, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 255, 2)
    return gray


def verify_h3(image_path: str = "test_goruntu.png"):
    import cv2
    from h2_canny_mask import get_adaptive_canny_mask

    base_dir = os.path.dirname(os.path.abspath(__file__))
    gray = cv2.imread(os.path.join(base_dir, image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        gray = _test_image()
    edges, _ = get_adaptive_canny_mask(gray)

    password = "YZM209-gizli-parola"
    message = "Samsun Universitesi - YZM209 gizli mesaj testi.".encode("utf-8")

    # Test 1: şifreleme -> bit -> bayt -> deşifreleme (tam tur)
    bits, info = prepare_bits(message, password, edges)
    recovered = decrypt_message(parse_payload(bits_to_bytes(bits)), password)
    t1 = recovered == message

    # Test 2: yanlış parola reddedilmeli
    try:
        decrypt_message(parse_payload(bits_to_bytes(bits)), "yanlis-parola")
        t2 = False
    except ValueError:
        t2 = True

    # Test 3: tek bit bozulması GCM etiketiyle yakalanmalı
    corrupted = bits.copy()
    corrupted[-1] ^= 1
    try:
        decrypt_message(parse_payload(bits_to_bytes(corrupted)), password)
        t3 = False
    except ValueError:
        t3 = True

    # Test 4: kapasiteyi aşan mesaj CapacityError vermeli
    too_long = b"A" * (max_message_bytes(edges) + 1)
    try:
        prepare_bits(too_long, password, edges)
        t4 = False
    except CapacityError as e:
        t4 = True
        overflow_msg = str(e)

    # Test 5: sınırdaki en uzun mesaj kabul edilmeli
    exact = b"B" * max_message_bytes(edges)
    bits_max, info_max = prepare_bits(exact, password, edges)
    t5 = bits_max.size <= info_max["kenar_piksel"]

    ok = lambda b: "BAŞARILI" if b else "BAŞARISIZ"
    print("-" * 62)
    print(f"Kenar pikseli (kapasite)        : {info['kenar_piksel']} bit ({info['bpp']:.4f} bpp)")
    print(f"Ek yük (başlık+salt+nonce+tag)  : {OVERHEAD} bayt")
    print(f"En uzun düz metin               : {max_message_bytes(edges)} bayt")
    print(f"Test mesajı                     : {len(message)} bayt -> {info['gerekli_bit']} bit "
          f"(%{info['kullanim_orani']:.1f} kapasite)")
    print(f"1) Şifrele/çöz tam tur          : {ok(t1)}")
    print(f"2) Yanlış parola reddi          : {ok(t2)}")
    print(f"3) Tek bit bozulması tespiti    : {ok(t3)}")
    print(f"4) Kapasite aşımı uyarısı       : {ok(t4)}")
    print(f"   -> {overflow_msg}")
    print(f"5) Sınır değerde kabul          : {ok(t5)}")
    print("-" * 62)
    return all([t1, t2, t3, t4, t5])


if __name__ == "__main__":
    raise SystemExit(0 if verify_h3() else 1)
