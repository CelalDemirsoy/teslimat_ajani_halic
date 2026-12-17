"""Teslimat turu - Genetik algoritma + deney fonksiyonları.
Gerekli: astar.py aynı klasörde. `python ga.py` yalnızca Örnekşehir testini çalıştırır (35 km beklenir).
Asıl deney `main.py` ile çalışır; öğrenci numarası ve depo/adres listesi orada tanımlıdır.
"""
import itertools
import math
import random
import statistics
from bisect import bisect_right

from astar import graf_kur, mesafe_matrisi, sifir_h

# ===== PARAMETRELER (hepsi burada; soru-cevapta tek yerden değişir) =====
POP = 50                # popülasyon
GEN = 200               # nesil sayısı
PC = 0.9                # çaprazlama olasılığı
PM = 0.1                # mutasyon olasılığı (BİREY BAŞINA: olasılıkla 1 swap)
N_CALISTIRMA = 10       # deneyde seed sayısı (i = 0..9)


# ---------- Temel işlemler ----------
def tur_uzunlugu(perm, depo, M):
    """Depo -> adresler -> depo. math.fsum: toplama Python sürümünden bağımsız (tam yuvarlanmış) olur;
    sum() Python 3.12'den itibaren telafili toplama kullanıyor ve son basamakta farklı sonuç veriyordu.
    9 basamağa yuvarlama, eşit uzunluklu turların (ör. 13,1 km) gerçekten eşit karşılaştırılmasını sağlar."""
    yol = [depo, *perm, depo]
    return round(math.fsum(M[(yol[i], yol[i + 1])] for i in range(len(yol) - 1)), 9)


# NOT: Rastgele seçimler yalnızca rng.random() ile yapılır (stdlib'in sample/choices algoritmalarına bağımlı değil).
def karistir(liste, rng):
    """Fisher-Yates karıştırma (yalnızca rng.random())."""
    a = liste[:]
    for i in range(len(a) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def iki_farkli_indeks(n, rng):
    """0..n-1 arasından birbirinden farklı iki indeks."""
    i = int(rng.random() * n)
    j = int(rng.random() * (n - 1))
    return i, (j + 1 if j >= i else j)


def rulet(populasyon, fitler, rng):
    """Fitness orantılı rulet seçimi (f = 1 / tur uzunluğu)."""
    kum, toplam = [], 0.0
    for f in fitler:
        toplam += f
        kum.append(toplam)
    return populasyon[min(bisect_right(kum, rng.random() * toplam), len(kum) - 1)]


def sirali_caprazlama(p1, p2, rng):
    """Order Crossover (OX): p1'den bir dilim al, kalanı p2'deki sırayla doldur."""
    n = len(p1)
    a, b = sorted(iki_farkli_indeks(n, rng))
    cocuk = [None] * n
    cocuk[a:b + 1] = p1[a:b + 1]
    kalan = [g for g in p2[b + 1:] + p2[:b + 1] if g not in cocuk[a:b + 1]]
    for i, g in zip([*range(b + 1, n), *range(0, a)], kalan):
        cocuk[i] = g
    return cocuk


def mutasyon(perm, pm, rng):
    """İki genin yer değiştirmesi. pm = birey başına olasılık."""
    perm = perm[:]
    if rng.random() < pm:
        i, j = iki_farkli_indeks(len(perm), rng)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


# ---------- Genetik algoritma ----------
def genetik_algoritma(M, depo, adresler, seed, pop=POP, gen=GEN, pc=PC, pm=PM):
    """Döner: (en_iyi_sıra, en_iyi_km, nesil_en_iyi[], nesil_ortalama[])."""
    rng = random.Random(seed)
    populasyon = [karistir(adresler, rng) for _ in range(pop)]
    en_iyi_hist, ort_hist = [], []
    en_iyi, en_iyi_km = None, float("inf")

    for _ in range(gen + 1):  # 0. nesil (rastgele) + 200 nesil
        uzunluk = [tur_uzunlugu(p, depo, M) for p in populasyon]
        i_best = min(range(pop), key=lambda i: uzunluk[i])
        if uzunluk[i_best] < en_iyi_km:
            en_iyi_km, en_iyi = uzunluk[i_best], populasyon[i_best][:]
        en_iyi_hist.append(min(uzunluk))
        ort_hist.append(math.fsum(uzunluk) / pop)

        fitler = [1.0 / u for u in uzunluk]
        yeni = [populasyon[i_best][:]]  # elitizm: en iyi aynen geçer
        while len(yeni) < pop:
            p1, p2 = rulet(populasyon, fitler, rng), rulet(populasyon, fitler, rng)
            if rng.random() < pc:
                c1, c2 = sirali_caprazlama(p1, p2, rng), sirali_caprazlama(p2, p1, rng)
            else:
                c1, c2 = p1[:], p2[:]
            yeni.append(mutasyon(c1, pm, rng))
            if len(yeni) < pop:
                yeni.append(mutasyon(c2, pm, rng))
        populasyon = yeni
    return en_iyi, en_iyi_km, en_iyi_hist, ort_hist


# ---------- Deney ----------
def deney(M, depo, adresler, pm, ogrenci_no, n=N_CALISTIRMA):
    """n çalıştırma (seed = ogrenci_no + i). Döner: sonuç listesi [(sıra, km, hist_best, hist_avg)]."""
    return [genetik_algoritma(M, depo, adresler, ogrenci_no + i, pm=pm) for i in range(n)]


def ozet(sonuclar):
    km = [s[1] for s in sonuclar]
    return {"en_iyi": min(km), "ortalama": statistics.mean(km), "std": statistics.pstdev(km), "km": km}


def kaba_kuvvet(M, depo, adresler):
    """Ek puan: tüm 8! sıralama. Döner: (optimum_km, optimum_sıra)."""
    return min((tur_uzunlugu(list(p), depo, M), list(p)) for p in itertools.permutations(adresler))


# ---------- Örnekşehir testi ----------
def ornek_sehir_testi():
    yollar = [("S", "A", 5), ("S", "B", 5), ("A", "C", 4), ("A", "E", 8), ("B", "C", 5),
              ("B", "D", 4), ("C", "E", 4), ("D", "E", 5), ("D", "F", 4), ("E", "G", 5),
              ("F", "G", 4)]
    graf = graf_kur(yollar)
    adresler = ["A", "B", "F", "G"]
    M = mesafe_matrisi(graf, ["S", *adresler], lambda hedef: sifir_h)  # ödev: h=0
    sonuclar = deney(M, "S", adresler, PM, ogrenci_no=0)
    o = ozet(sonuclar)
    print("Örnekşehir GA (10 seed):", o["km"])
    assert o["en_iyi"] == 35, o
    print("En iyi tur:", min(sonuclar, key=lambda s: s[1])[0], "= 35 km  -> test geçti.")


if __name__ == "__main__":
    ornek_sehir_testi()
