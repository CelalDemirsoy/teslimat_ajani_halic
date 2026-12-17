"""Teslimat Ajanı - ANA DOSYA. Tek komutla her şeyi çalıştırır:  python main.py
Gerekli dosyalar aynı klasörde: astar.py, ga.py, noktalar.csv, yollar.csv

ÇIKTILAR: astar_tablosu.csv, deney_sonuclari.csv, mutasyon_tablosu.csv, ek_deney_tablosu.csv,
          ga_grafik.png, mutasyon_karsilastirma.png, harita.png, harita.html (folium varsa), sonuclar.json
Hızlı mod (yalnızca 10 seed'lik GA, dosya yazmaz):  python main.py --hizli --pm 0.2
"""
import argparse
import csv
import json
import platform
import statistics
from math import cos, radians

from astar import astar, csv_oku, dogrula, kus_ucusu_h, sifir_h, mesafe_matrisi
from ga import genetik_algoritma, kaba_kuvvet, POP, GEN, PC, PM, N_CALISTIRMA

# =========================  AYARLAR  =========================
OGRENCI_NO = 2322120069             # öğrenci numarası (seed = OGRENCI_NO + i, i = 0..9)
DEPO = "Eminönü"
ADRESLER = ["Ayasofya", "Çemberlitaş", "Kapalıçarşı", "Beyazıt",
            "Süleymaniye", "Karaköy", "Galata Kulesi", "Taksim"]
PM_KARSILASTIRMA = [0.0, 0.05, 0.1, 0.3]   # mutasyon duyarlılık tablosu (10 seed)
EK_CALISTIRMA = 200                        # ek (dayanıklılık) deneyi: kaç seed
EK_PM = [0.0, 0.05, 0.1, 0.3, 1.0]         # ek deneyde denenen pm değerleri
ETIKET_YONU = {"Kapalıçarşı": "sag", "Galata Kulesi": "sag", "Beyazıt": "alt"}  # haritada okunurluk
# ================================================================


def ilk_nesil_en_iyi(hist_best, en_iyi_km):
    """Çalıştırmanın kendi en iyi değerine (takılanlar için 13,1 km gibi) ilk ulaşıldığı nesil."""
    return next(i for i, v in enumerate(hist_best) if v <= en_iyi_km + 1e-9)


def a_yildiz_tablosu(graf, koord):
    satirlar = []
    for ad in ADRESLER:
        yol_h, km_h, sira_h = astar(graf, DEPO, ad, kus_ucusu_h(koord, ad))
        yol_0, km_0, sira_0 = astar(graf, DEPO, ad, sifir_h)
        assert abs(km_h - km_0) < 1e-9, f"{ad}: h ile h=0 farklı km (h kabul edilebilir değil?)"
        satirlar.append({
            "adres": ad, "yol": " > ".join(yol_h), "km": round(km_h, 2),
            "acilan_h": len(sira_h), "acilan_h0": len(sira_0),
            "tasarruf_yuzde": round(100 * (1 - len(sira_h) / len(sira_0)), 1),
            "acilma_sirasi_h": " > ".join(sira_h),
        })
    return satirlar


def tam_rota(graf, koord, sira):
    dur = [DEPO, *sira, DEPO]
    rota = [dur[0]]
    for a, b in zip(dur, dur[1:]):
        yol, _, _ = astar(graf, a, b, kus_ucusu_h(koord, b))
        rota += yol[1:]
    return rota


def calistir_seti(M, pm):
    return [genetik_algoritma(M, DEPO, ADRESLER, OGRENCI_NO + i, pm=pm) for i in range(N_CALISTIRMA)]


# ---- Görsel stil (tek yerden değiştirilir) ----
RENK = dict(ana="#0F5C4D", vurgu="#F59E0B", tur="#9D174D", yol="#0E7490", zemin="#FBFAF7", izgara="#D9E2DD",
            ara="#94A3B8", yazi="#1F2933", kenar="#C9D6CF")


def _vir(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def _vir_kisa(x):
    """12.80 -> '12,8'; 14.25 -> '14,25'; 14.0 -> '14' (eksen etiketleri yuvarlanıp yanıltmasın)."""
    return f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def grafikler(sonuc_pm, sonuc_0, opt_km):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    def stil(ax, baslik):
        ax.set_facecolor(RENK["zemin"])
        ax.grid(color=RENK["izgara"], lw=.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(RENK["kenar"])
        ax.set_xlabel("Nesil", color=RENK["yazi"]); ax.tick_params(colors=RENK["yazi"])
        ax.set_title(baslik, color=RENK["ana"], fontsize=11, weight="bold", loc="left")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _vir_kisa(v)))
        ax.axhline(opt_km, color=RENK["tur"], ls="--", lw=1.2)
        ax.text(GEN * 0.02, opt_km, f"optimum {_vir(opt_km, 1)} km (kaba kuvvet)", color=RENK["tur"], fontsize=8, va="top", ha="left")
        ax.set_ylim(bottom=opt_km - 0.12)

    _, _, eb, ort = sonuc_pm[0]
    fig, ax = plt.subplots(figsize=(7, 4)); fig.patch.set_facecolor("white")
    ax.plot(ort, color=RENK["vurgu"], lw=1.4, label="Popülasyon ortalaması")
    ax.plot(eb, color=RENK["ana"], lw=2.6, label="En iyi birey")
    stil(ax, f"Seed {OGRENCI_NO}, pm = {_vir(PM, 1)}: nesle göre tur uzunluğu")
    ax.set_ylabel("Tur uzunluğu (km)", color=RENK["yazi"]); ax.legend(frameon=False, loc="center right")
    fig.tight_layout(); fig.savefig("ga_grafik.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4)); fig.patch.set_facecolor("white")
    for sonuc, etiket, renk in ((sonuc_pm, f"pm = {_vir(PM, 1)} (mutasyonlu)", RENK["ana"]), (sonuc_0, "pm = 0 (mutasyonsuz)", RENK["tur"])):
        egri = [statistics.mean(s[2][g] for s in sonuc) for g in range(GEN + 1)]
        ax.plot(egri, color=renk, lw=2.4, label=etiket)
    stil(ax, f"{N_CALISTIRMA} çalıştırmanın ortalama en iyi turu")
    ax.set_ylabel("En iyi tur (km)", color=RENK["yazi"]); ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig("mutasyon_karsilastirma.png", dpi=170); plt.close(fig)


def harita_png(koord, yollar, a_yol, tur_rota, sira):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    k = cos(radians(41.0))
    xy = {n: (b * k, e) for n, (e, b) in koord.items()}
    xs = [p[0] for p in xy.values()]; ys = [p[1] for p in xy.values()]
    xorta = (min(xs) + max(xs)) / 2
    gen, yuk = max(xs) - min(xs), max(ys) - min(ys)
    fig, ax = plt.subplots(figsize=(7.2, 7.2 * (yuk + 0.006) / (gen + 0.012)))
    fig.patch.set_facecolor(RENK["zemin"]); ax.set_facecolor(RENK["zemin"])
    for a, b, km in yollar:
        (x1, y1), (x2, y2) = xy[a], xy[b]
        ax.plot([x1, x2], [y1, y2], color=RENK["kenar"], lw=1.6, zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, _vir(km, 2).rstrip("0").rstrip(","), fontsize=7, color="#5B6B64", ha="center", va="center",
                zorder=4.5, bbox=dict(boxstyle="round,pad=0.12", fc=RENK["zemin"], ec="none", alpha=.97))
    for a, b in zip(a_yol, a_yol[1:]):
        ax.plot(*zip(xy[a], xy[b]), color=RENK["yol"], lw=7, alpha=.35, zorder=3, solid_capstyle="round")
    for a, b in zip(tur_rota, tur_rota[1:]):
        ax.annotate("", xy=xy[b], xytext=xy[a], zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=RENK["tur"], lw=1.9, shrinkA=10, shrinkB=10, mutation_scale=11))
    for n, (x, y) in xy.items():
        renk = RENK["ana"] if n == DEPO else (RENK["vurgu"] if n in ADRESLER else RENK["ara"])
        ax.scatter(x, y, s=330, color=renk, zorder=5, edgecolor="white", linewidth=1.8)
        if n == DEPO:
            ax.text(x, y, "D", fontsize=9, ha="center", va="center", color="white", weight="bold", zorder=6)
        elif n in sira:
            ax.text(x, y, str(sira.index(n) + 1), fontsize=9, ha="center", va="center", color=RENK["yazi"], weight="bold", zorder=6)
        yon = ETIKET_YONU.get(n, "sag" if x >= xorta else "sol")
        kutu = dict(boxstyle="round,pad=0.15", fc=RENK["zemin"], ec="none", alpha=.9)
        if yon == "alt":
            ax.text(x, y - 0.0011, n, fontsize=8.5, ha="center", va="top", zorder=6, bbox=kutu, color=RENK["yazi"])
        else:
            ax.text(x + (0.0009 if yon == "sag" else -0.0009), y, n, fontsize=8.5, color=RENK["yazi"],
                    ha="left" if yon == "sag" else "right", va="center", zorder=6, bbox=kutu)
    ax.set_xlim(min(xs) - 0.0035, max(xs) + 0.0075); ax.set_ylim(min(ys) - 0.0020, max(ys) + 0.0020)
    ax.set_aspect("equal"); ax.axis("off")
    ozel = [Line2D([0], [0], color=RENK["yol"], lw=6, alpha=.4, label=f"A* yolu (depo → {a_yol[-1]})"),
            Line2D([0], [0], color=RENK["tur"], lw=2, marker=">", markersize=6, label="GA teslimat turu"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=RENK["ana"], markersize=10, label="Depo (D)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=RENK["vurgu"], markersize=10, label="Teslimat adresi (sıra no)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=RENK["ara"], markersize=10, label="Ara düğüm")]
    ax.legend(handles=ozel, loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor=RENK["kenar"], framealpha=.95)
    fig.savefig("harita.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)


def harita_html(koord, yollar, a_yol, tur_rota, sira):
    try:
        import folium
    except ImportError:
        print("(folium kurulu değil: `pip install folium` ile harita.html de üretebilirsin)")
        return
    m = folium.Map(location=koord[DEPO], zoom_start=15)
    for a, b, km in yollar:
        folium.PolyLine([koord[a], koord[b]], color="gray", weight=2, tooltip=f"{a}–{b}: {km} km").add_to(m)
    folium.PolyLine([koord[n] for n in a_yol], color="blue", weight=6, opacity=.6, tooltip="A* yolu").add_to(m)
    folium.PolyLine([koord[n] for n in tur_rota], color="red", weight=3, tooltip="GA teslimat turu").add_to(m)
    for n, c in koord.items():
        renk = "green" if n == DEPO else ("orange" if n in ADRESLER else "gray")
        etiket = n + (f" (teslimat #{sira.index(n) + 1})" if n in sira else "")
        folium.Marker(c, tooltip=etiket, icon=folium.Icon(color=renk)).add_to(m)
    m.save("harita.html")


def main():
    ap = argparse.ArgumentParser(description="Teslimat ajanı. Hızlı deneme için: python main.py --hizli --pm 0.2")
    ap.add_argument("--hizli", action="store_true", help="yalnızca 10 seed'lik GA'yı verilen pm ile çalıştır (dosya yazmaz)")
    ap.add_argument("--pm", type=float, default=PM, help="hızlı moddaki mutasyon oranı")
    args = ap.parse_args()

    koord, graf, yollar = csv_oku("noktalar.csv", "yollar.csv")
    dogrula(koord, yollar)
    assert DEPO in koord and all(a in koord for a in ADRESLER), "DEPO/ADRESLER adları noktalar.csv ile uyuşmuyor"

    if args.hizli:  # Hızlı mod: yalnızca 10 seed'lik GA, dosya yazmaz
        M = mesafe_matrisi(graf, [DEPO, *ADRESLER], lambda hedef: kus_ucusu_h(koord, hedef))
        opt_km, _ = kaba_kuvvet(M, DEPO, ADRESLER)
        sn = [genetik_algoritma(M, DEPO, ADRESLER, OGRENCI_NO + i, pm=args.pm) for i in range(N_CALISTIRMA)]
        for i, s_ in enumerate(sn):
            print(f"seed {OGRENCI_NO + i}: {s_[1]:.3f} km  {'(optimum)' if abs(s_[1] - opt_km) < 1e-9 else ''}")
        km = [s_[1] for s_ in sn]
        print(f"pm={args.pm}: en iyi {min(km):.3f}, ortalama {statistics.mean(km):.3f}, "
              f"optimuma ulaşan {sum(abs(k - opt_km) < 1e-9 for k in km)}/{N_CALISTIRMA} (optimum {opt_km:.3f} km)")
        return

    # ---- A* ----
    tablo = a_yildiz_tablosu(graf, koord)
    with open("astar_tablosu.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tablo[0])); w.writeheader(); w.writerows(tablo)
    top_h, top_0 = sum(t["acilan_h"] for t in tablo), sum(t["acilan_h0"] for t in tablo)
    print("\n== A* (depo -> adres) ==")
    for t in tablo:
        print(f"{t['adres']:<14} {t['km']:>6} km | açılan: h={t['acilan_h']:>2}  h0={t['acilan_h0']:>2}  (%{t['tasarruf_yuzde']})")
    print(f"TOPLAM açılan: h={top_h}, h=0: {top_0}  -> %{100 * (1 - top_h / top_0):.1f} tasarruf")

    # ---- Mesafe matrisi (36 çift, kendi A*'ımızla) ----
    M = mesafe_matrisi(graf, [DEPO, *ADRESLER], lambda hedef: kus_ucusu_h(koord, hedef))

    # ---- Genetik algoritma deneyi ----
    sonuc_pm, sonuc_0 = calistir_seti(M, PM), calistir_seti(M, 0.0)
    opt_km, opt_sira = kaba_kuvvet(M, DEPO, ADRESLER)

    def ozet(sonuclar):
        km = [s[1] for s in sonuclar]
        return {"en_iyi": round(min(km), 3), "ortalama": round(statistics.mean(km), 3),
                "std": round(statistics.pstdev(km), 3),
                "optimuma_ulasan": sum(abs(k - opt_km) < 1e-9 for k in km),
                "ort_yakinsama_nesli": round(statistics.mean(ilk_nesil_en_iyi(s[2], s[1]) for s in sonuclar), 1)}

    with open("deney_sonuclari.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["pm", "seed", "en_iyi_tur", "km", "optimum_mu"])
        for pm, sonuclar in ((PM, sonuc_pm), (0.0, sonuc_0)):
            for i, s in enumerate(sonuclar):
                w.writerow([pm, OGRENCI_NO + i, " > ".join([DEPO, *s[0], DEPO]), round(s[1], 3),
                            abs(s[1] - opt_km) < 1e-9])

    mut_tablo = {}
    for pm in PM_KARSILASTIRMA:
        mut_tablo[pm] = ozet(sonuc_pm if pm == PM else sonuc_0 if pm == 0.0 else calistir_seti(M, pm))
    with open("mutasyon_tablosu.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["pm", "en_iyi", "ortalama", "std", "optimuma_ulasan", "ort_yakinsama_nesli"])
        for pm, o in mut_tablo.items():
            w.writerow([pm, o["en_iyi"], o["ortalama"], o["std"], o["optimuma_ulasan"], o["ort_yakinsama_nesli"]])

    # ---- Ek (dayanıklılık) deneyi: aynı ayarlar, çok daha fazla seed ----
    ek = {}
    for pm in EK_PM:
        km = [genetik_algoritma(M, DEPO, ADRESLER, OGRENCI_NO + i, pm=pm)[1] for i in range(EK_CALISTIRMA)]
        ek[pm] = {"optimuma_ulasan": sum(abs(k - opt_km) < 1e-9 for k in km), "ortalama": round(statistics.mean(km), 3),
                  "std": round(statistics.pstdev(km), 3)}
    with open("ek_deney_tablosu.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["pm", "calistirma", "optimuma_ulasan", "ortalama", "std"])
        for pm, o in ek.items():
            w.writerow([pm, EK_CALISTIRMA, o["optimuma_ulasan"], o["ortalama"], o["std"]])

    print(f"\n== Genetik algoritma ({N_CALISTIRMA} seed: {OGRENCI_NO}..{OGRENCI_NO + N_CALISTIRMA - 1}) ==")
    print(f"Kaba kuvvet optimum: {opt_km:.3f} km  ({DEPO}-{'-'.join(opt_sira)}-{DEPO})")
    print(f"{'pm':>5} | {'en iyi':>7} | {'ort.':>7} | {'std':>5} | optimuma | yakınsama nesli")
    for pm, o in mut_tablo.items():
        print(f"{pm:>5} | {o['en_iyi']:>7} | {o['ortalama']:>7} | {o['std']:>5} | {o['optimuma_ulasan']:>2}/{N_CALISTIRMA}    | {o['ort_yakinsama_nesli']}")

    print(f"\n== Ek deney ({EK_CALISTIRMA} seed) ==")
    for pm, o in ek.items():
        print(f"pm={pm:>4}: optimuma {o['optimuma_ulasan']}/{EK_CALISTIRMA} (%{100 * o['optimuma_ulasan'] / EK_CALISTIRMA:.1f}), ort {o['ortalama']}")

    # ---- Grafik + harita ----
    en_iyi_calistirma = min(sonuc_pm, key=lambda s: s[1])
    sira = en_iyi_calistirma[0]
    tur_rota = tam_rota(graf, koord, sira)
    uzak = max(tablo, key=lambda t: t["km"])
    a_yol = uzak["yol"].split(" > ")
    grafikler(sonuc_pm, sonuc_0, opt_km)
    harita_png(koord, yollar, a_yol, tur_rota, sira)
    harita_html(koord, yollar, a_yol, tur_rota, sira)

    with open("sonuclar.json", "w", encoding="utf-8") as f:
        json.dump({"ogrenci_no": OGRENCI_NO, "python": platform.python_version(),
                   "ek_deney": {str(k): v for k, v in ek.items()}, "parametreler": dict(POP=POP, GEN=GEN, PC=PC, PM=PM),
                   "kaba_kuvvet": {"km": round(opt_km, 3), "sira": opt_sira},
                   "en_iyi_tur": {"km": round(en_iyi_calistirma[1], 3), "sira": sira, "tam_rota": tur_rota},
                   "astar": tablo, "mutasyon": {str(k): v for k, v in mut_tablo.items()}},
                  f, ensure_ascii=False, indent=2)
    print("\nBitti. Dosyalar: astar_tablosu.csv, deney_sonuclari.csv, mutasyon_tablosu.csv, "
          "ek_deney_tablosu.csv, ga_grafik.png, mutasyon_karsilastirma.png, harita.png, harita.html, sonuclar.json")


if __name__ == "__main__":
    main()
