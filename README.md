# Kendi Haritamda Teslimat Ajanı — Celal Demirsoy (2322120069)

Yapay Zeka dönem projesi. Bölge: İstanbul, Haliç çevresi (Eminönü – Sultanahmet – Beyazıt – Karaköy – Taksim).

Ajan iki iş yapar:
1. **En kısa yol:** depodan bir adrese A* ile (h = haversine kuş uçuşu mesafe); h = 0 ile karşılaştırılır.
2. **Teslimat turu:** depodan çıkıp 8 adresi dolaşarak depoya dönen kısa tur, genetik algoritma ile; kaba kuvvetle doğrulanır.

## Noktaların rolleri (`noktalar.csv`, 12 nokta)
| Rol | Noktalar |
|---|---|
| **Depo** | Eminönü |
| **Teslimat adresleri (8)** | Ayasofya, Çemberlitaş, Kapalıçarşı, Beyazıt, Süleymaniye, Karaköy, Galata Kulesi, Taksim |
| Ara düğümler (3) | Sirkeci, Atatürk Köprüsü, Şişhane |

Roller `main.py` başındaki `DEPO` ve `ADRESLER` değişkenlerinde tanımlıdır.

## Dosyalar
- `noktalar.csv`: ad, enlem, boylam (koordinatlar Wikipedia ve harita sitelerinden)
- `yollar.csv`: a, b, km (18 çift yönlü yol; km değerleri Google Haritalar yürüyüş rotasından)
- `astar.py`: haversine, veri doğrulama, A*, mesafe matrisi, Örnekşehir testi
- `ga.py`: genetik algoritma, deney fonksiyonları, kaba kuvvet, Örnekşehir testi
- `main.py`: tüm deneyi çalıştırır; `OGRENCI_NO`, depo/adres listesi ve deney ayarları başındadır

## Gereksinimler
- Python 3.10 veya üstü (3.10, 3.11, 3.12 ve 3.13'te çalıştırılıp test edildi)
- `matplotlib` (zorunlu; grafikler ve harita için)
- `folium` (isteğe bağlı; yalnızca `harita.html` için)

```
pip install matplotlib folium
```

## Çalıştırma
Tüm dosyalar aynı klasörde olmalıdır. Çıktılar çalışma klasörüne yazılır.

```
python astar.py     # Örnekşehir testi (A*): 17 km, açılan düğüm 5 ve 8
python ga.py        # Örnekşehir testi (GA): optimum tur 35 km
python main.py      # tam deney, tablolar, grafikler, harita (yaklaşık 1 dakika)
```

### Hızlı mod
```
python main.py --hizli --pm 0.2
```
Yalnızca 10 seed'lik genetik algoritmayı verilen mutasyon oranıyla çalıştırır (yaklaşık 1 saniye, dosya yazmaz).
Parametreler (`POP, GEN, PC, PM`) `ga.py` başındadır; `OGRENCI_NO` ve depo/adres listesi `main.py` başındadır.

## Çıktılar (`python main.py` üretir)
`astar_tablosu.csv`, `deney_sonuclari.csv`, `mutasyon_tablosu.csv`, `ek_deney_tablosu.csv`,
`ga_grafik.png`, `mutasyon_karsilastirma.png`, `harita.png`, `harita.html` (folium varsa), `sonuclar.json`

## Deneyler
- **Ana deney (ödevin istediği):** 10 seed (öğrenci no + i, i = 0…9), pm = 0,1 ve pm = 0; her çalıştırmanın en iyi turu `deney_sonuclari.csv` dosyasındadır. Mutasyon duyarlılığı (pm = 0; 0,05; 0,1; 0,3) `mutasyon_tablosu.csv` dosyasındadır.
- **Ek dayanıklılık deneyi:** 200 seed (öğrenci no + i, i = 0…199), 5 farklı pm (`ek_deney_tablosu.csv`).

### Beklenen sonuçlar (rapordaki değerler)
| Ölçüt | Değer |
|---|---|
| A*: depodan 8 adrese toplam açılan düğüm | h = kuş uçuşu: 27, h = 0: 62 (%56,5 tasarruf) |
| Kaba kuvvet (8! = 40.320 sıralama) optimum tur | 12,8 km |
| GA, 10 seed, optimuma ulaşan | pm = 0,1: 7/10; pm = 0: 9/10 |
| GA, 200 seed, optimuma ulaşan | pm = 0: 128; 0,05: 120; 0,1: 117; 0,3: 117; 1,0: 116 |

## Tekrarlanabilirlik
- Rastgele seçimler yalnızca `random.Random(seed).random()` ile yapılır.
- Python 3.12'den itibaren `sum()` ondalıklı sayıları telafili toplar; bu, tur uzunluğunun son basamağını değiştirip GA'nın gidişatını etkiliyordu. Bu yüzden `ga.py` tur uzunluğunu `math.fsum` ile toplayıp 9 basamağa yuvarlar.
- Ek deneydeki 5 pm değeri × 200 seed = 1000 GA çalıştırmasının çıktısı (nesil geçmişleri dahil) Python 3.10, 3.11, 3.12 ve 3.13'te birebir aynıdır.

## Yapay zeka kullanımı
Yapay zeka aracının nasıl kullanıldığı raporun ekindeki "Yapay zeka kullanım beyanı" bölümünde anlatılmıştır.
