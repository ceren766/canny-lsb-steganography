"""
SENARYO 1: 6 kullanıcının hepsi parçasını gönderdi. Alıcı yapbozu KENDİSİ çözer.

  python yapboz_demo/senaryo1_yapboz.py             # pencerede tıklayarak çöz
  python yapboz_demo/senaryo1_yapboz.py --terminal  # pencere açılmazsa: sırayı yazarak çöz

Pencerede: bir parçaya tıkla, sonra başka bir parçaya tıkla -> yer değiştirirler.
"Kontrol et" düğmesi: her parça bulunduğu konumun parolasıyla okunur ve AES-GCM ile
doğrulanır. Dizilim doğruysa gizli mesaj ekranda görünür, yanlışsa mesaj çıkmaz.
"""

import argparse
import sys

import numpy as np

import ortak


class Yapboz:
    def __init__(self, parcalar, parola):
        self.adlar = [a for a, _ in parcalar]
        self.goruntuler = [g for _, g in parcalar]
        self.parola = parola
        self.dizilim = list(range(len(parcalar)))   # konum -> parça indeksi (başta karışık geldiği gibi)
        self.onbellek = {}
        self.deneme = 0

    def degistir(self, k1, k2):
        self.dizilim[k1], self.dizilim[k2] = self.dizilim[k2], self.dizilim[k1]

    def kontrol(self):
        self.deneme += 1
        return ortak.coz([self.goruntuler[i] for i in self.dizilim], self.parola, self.onbellek)

    def goruntu(self):
        return ortak.birlestir([self.goruntuler[i] for i in self.dizilim])


def terminal(yb):
    print("Parçalar:", ", ".join(f"{i + 1}={a}" for i, a in enumerate(yb.adlar)))
    print("Konumlar:  0 1 2 (üst satır)  /  3 4 5 (alt satır)")
    print("Her konuma hangi kullanıcının parçası gelecek? Örnek: 3 1 6 2 5 4  (çıkmak için q)")
    while True:
        s = input("Dizilim > ").strip()
        if s.lower() == "q":
            return
        try:
            d = [int(t) - 1 for t in s.split()]
            assert sorted(d) == list(range(ortak.N))
        except Exception:
            print("6 farklı numara (1-6) yaz.")
            continue
        yb.dizilim = d
        msg = yb.kontrol()
        if msg:
            print(f"\nDOĞRU! ({yb.deneme}. deneme)  Gizli mesaj: {msg.decode('utf-8')}")
            return
        print("Yanlış dizilim: AES-GCM doğrulaması geçmedi, mesaj okunamadı. Tekrar dene.")


def pencere(yb):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    ph, pw = yb.goruntuler[0].shape
    genislik = max(6.0, 3 * 3.05 * pw / ph / 0.88)          # parçalar arasında boşluk kalmasın
    fig = plt.figure("Senaryo 1 - Yapbozu sen çöz", figsize=(genislik, 8.2))
    eksenler = []
    for k in range(ortak.N):
        r, c = divmod(k, ortak.SUTUN)
        ax = fig.add_axes([0.06 + c * 0.295, 0.50 - r * 0.38, 0.29, 0.37])  # noqa
        ax.set_xticks([]), ax.set_yticks([])
        eksenler.append(ax)
    durum = {"secili": None}
    baslik = fig.suptitle("Bir parçaya tıkla, sonra yer değiştireceği parçaya tıkla", fontsize=12)

    def ciz():
        for k, ax in enumerate(eksenler):
            ax.clear()
            ax.imshow(yb.goruntuler[yb.dizilim[k]], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([])
            ax.text(6, 18, yb.adlar[yb.dizilim[k]].replace(".png", ""), fontsize=8, color="black",
                    bbox=dict(facecolor="yellow", alpha=0.8, pad=1.5))
            renk = "red" if durum["secili"] == k else "black"
            for s in ax.spines.values():
                s.set_edgecolor(renk), s.set_linewidth(4 if renk == "red" else 0.5)
        fig.canvas.draw_idle()

    def tikla(ev):
        if ev.inaxes not in eksenler:
            return
        k = eksenler.index(ev.inaxes)
        if durum["secili"] is None:
            durum["secili"] = k
        else:
            yb.degistir(durum["secili"], k)
            durum["secili"] = None
        ciz()

    def kontrol(_):
        baslik.set_text("Kontrol ediliyor (her parça kendi konumunun parolasıyla okunuyor)...")
        baslik.set_color("black")
        fig.canvas.draw()
        fig.canvas.flush_events()
        msg = yb.kontrol()
        if msg:
            baslik.set_text(f"DOĞRU DİZİLİM ({yb.deneme}. deneme)\nGizli mesaj: {msg.decode('utf-8')}")
            baslik.set_color("green")
        else:
            baslik.set_text("Yanlış dizilim: AES-GCM doğrulaması geçmedi, mesaj okunamadı")
            baslik.set_color("red")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", tikla)
    dugme = Button(fig.add_axes([0.40, 0.02, 0.2, 0.06]), "Kontrol et")
    dugme.on_clicked(kontrol)
    ciz()
    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parola", default=ortak.VARSAYILAN_PAROLA)
    ap.add_argument("--terminal", action="store_true")
    a = ap.parse_args()
    parcalar = ortak.parcalari_yukle()
    if len(parcalar) != ortak.N:
        sys.exit(f"6 parça bekleniyordu, {len(parcalar)} bulundu. Önce: python yapboz_demo/hazirla.py")
    yb = Yapboz(parcalar, a.parola)
    terminal(yb) if a.terminal else pencere(yb)


if __name__ == "__main__":
    main()
