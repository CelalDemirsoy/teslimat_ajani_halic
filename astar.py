"""Teslimat ajanı - A* modülü + Örnekşehir testi.
Çalıştır: python astar.py  (Örnekşehir testi; tüm assert'ler geçmeli)
"""
import csv
import heapq
import itertools
from collections import defaultdict
from math import radians, sin, cos, asin, sqrt

R_DUNYA = 6371.0  # km


# ---------- Harita ----------
def haversine(p, q):
    """p, q = (enlem, boylam) derece; sonuç km (kuş uçuşu)."""
    la1, lo1, la2, lo2 = map(radians, (*p, *q))
    a = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 2 * R_DUNYA * asin(sqrt(a))


def graf_kur(yollar):
    """yollar = [(a, b, km), ...] -> çift yönlü komşuluk sözlüğü."""
    g = defaultdict(dict)
    for a, b, km in yollar:
        g[a][b] = km
        g[b][a] = km
    return g


def csv_oku(noktalar_csv="noktalar.csv", yollar_csv="yollar.csv"):
    with open(noktalar_csv, encoding="utf-8") as f:
        koord = {r["ad"]: (float(r["enlem"]), float(r["boylam"])) for r in csv.DictReader(f)}
    with open(yollar_csv, encoding="utf-8") as f:
        yollar = [(r["a"], r["b"], float(r["km"])) for r in csv.DictReader(f)]
    return koord, graf_kur(yollar), yollar


def dogrula(koord, yollar):
    """Veri kontrolü: km >= haversine (h kabul edilebilir kalsın) ve graf bağlı mı."""
    for a, b, km in yollar:
        alt = haversine(koord[a], koord[b])
        assert km >= alt - 1e-9, f"{a}-{b}: km={km} < kuş uçuşu {alt:.2f}"
    g = graf_kur(yollar)
    ilk = next(iter(koord))
    gorulen, yig = {ilk}, [ilk]
    while yig:
        for v in g[yig.pop()]:
            if v not in gorulen:
                gorulen.add(v)
                yig.append(v)
    assert gorulen == set(koord), f"Bağlı değil, ulaşılamayan: {set(koord) - gorulen}"
    print(f"Veri OK: {len(koord)} nokta, {len(yollar)} yol, graf bağlı, km >= haversine.")


# ---------- A* ----------
TR_ALFABE = "abcçdefgğhıijklmnoöprsştuüvyz"


def alfabetik_anahtar(ad):
    """Türk alfabesine göre sıralama anahtarı (Python'un varsayılan sıralaması Ç, Ş, İ, ı'yı yanlış yere koyar).
    Eşit f değerinde 'alfabetik sıra' bu anahtarla uygulanır. Alfabede olmayan karakterler (boşluk, rakam, q, w, x) sona gider."""
    ad = ad.replace("İ", "i").replace("I", "ı").lower()
    return [TR_ALFABE.index(c) if c in TR_ALFABE else len(TR_ALFABE) + ord(c) for c in ad]



def astar(graf, baslangic, hedef, h):
    """h(n) = n'den hedefe sezgisel. Hedef testi düğüm AÇILIRKEN yapılır.
    Eşit f'de Türk alfabesine göre alfabetik sıra. Döner: (yol, km, açılma_sırası)."""
    kuyruk = [(h(baslangic), alfabetik_anahtar(baslangic), baslangic)]
    g = {baslangic: 0.0}
    ebeveyn = {baslangic: None}
    kapali, sira = set(), []
    while kuyruk:
        _, _, n = heapq.heappop(kuyruk)
        if n in kapali:  # eski (daha kötü) kayıt
            continue
        kapali.add(n)
        sira.append(n)  # düğüm açıldı
        if n == hedef:
            yol, x = [], n
            while x is not None:
                yol.append(x)
                x = ebeveyn[x]
            return yol[::-1], g[n], sira
        for komsu, km in graf[n].items():
            yeni = g[n] + km
            if komsu not in g or yeni < g[komsu] - 1e-12:
                g[komsu] = yeni
                ebeveyn[komsu] = n
                # f'yi yuvarla: kayan noktalı sahte farklar alfabetik eşitliği bozmasın
                heapq.heappush(kuyruk, (round(yeni + h(komsu), 9), alfabetik_anahtar(komsu), komsu))
    return None, float("inf"), sira


def kus_ucusu_h(koord, hedef):
    return lambda n: haversine(koord[n], koord[hedef])


def sifir_h(_):
    return 0.0


def mesafe_matrisi(graf, dugumler, h_fabrikasi):
    """Tüm düğüm çiftleri için A* mesafesi (36 çift = depo + 8 adres)."""
    M = {}
    for a, b in itertools.combinations(dugumler, 2):
        _, km, _ = astar(graf, a, b, h_fabrikasi(b))
        M[(a, b)] = M[(b, a)] = km
    return M


# ---------- Örnekşehir testi ----------
def ornek_sehir_testi():
    yollar = [("S", "A", 5), ("S", "B", 5), ("A", "C", 4), ("A", "E", 8), ("B", "C", 5),
              ("B", "D", 4), ("C", "E", 4), ("D", "E", 5), ("D", "F", 4), ("E", "G", 5),
              ("F", "G", 4)]
    graf = graf_kur(yollar)
    hdeg = {"S": 15, "A": 13, "B": 11, "C": 9, "D": 7, "E": 5, "F": 3, "G": 0}

    yol, km, sira = astar(graf, "S", "G", lambda n: hdeg[n])
    assert yol == ["S", "B", "D", "F", "G"] and km == 17 and sira == list("SBDFG"), (yol, km, sira)
    print("A*, h=kuş uçuşu:", "-".join(yol), km, "km | açılma:", " ".join(sira), f"({len(sira)} düğüm)")

    yol, km, sira = astar(graf, "S", "G", sifir_h)
    assert yol == ["S", "B", "D", "F", "G"] and km == 17 and sira == list("SABCDEFG"), (yol, km, sira)
    print("A*, h=0        :", "-".join(yol), km, "km | açılma:", " ".join(sira), f"({len(sira)} düğüm)")

    # Teslimat turu için mesafeler h=0 ile; kaba kuvvetle optimum tur 35 km mi?
    dugum = ["S", "A", "B", "F", "G"]
    M = mesafe_matrisi(graf, dugum, lambda hedef: sifir_h)
    en_iyi = min(
        (M[("S", p[0])] + sum(M[(p[i], p[i + 1])] for i in range(len(p) - 1)) + M[(p[-1], "S")], p)
        for p in itertools.permutations(["A", "B", "F", "G"])
    )
    assert en_iyi[0] == 35, en_iyi
    print("Optimum tur (kaba kuvvet):", "-".join(["S", *en_iyi[1], "S"]), en_iyi[0], "km")
    print("\nTüm testler geçti.")


if __name__ == "__main__":
    ornek_sehir_testi()
