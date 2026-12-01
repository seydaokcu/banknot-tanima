# Klasik Yöntem — Ölçülmüş Sonuç Tabloları

### Tablo 1 — Renk uzayı

| Yöntem | Histogram | A - renk aralığı | B - referans |
|---|---|---|---|
| Gri | 32 kutu | uygulanamaz (ton yok) | %34,5 |
| BGR | B x G x R (8x8x8) | uygulanamaz (ton yok) | %68,0 |
| HLS | H x S (30x4) | %54,0 | %73,5 |
| HSV | H x S (30x4) | %61,6 | %78,0 |

### Tablo 2 — Bulanıklaştırma

| Yöntem | Kenar koruma | Gürültü giderme | Doğruluk |
|---|---|---|---|
| Yok | - | - | %60,7 |
| Ortalama (cv2.blur) | Düşük | Orta | %61,3 |
| filter2D (5x5 / 25) | Düşük | Orta | %61,3 |
| Gaussian | Düşük-Orta | Yüksek | %61,6 |
| Median | Orta | Çok yüksek (tuz-biber) | %61,0 |
| Bilateral | Yüksek | Orta-Yüksek | %61,3 |

### Tablo 3 — Eşikleme

| Yöntem | Işık değişimine dayanıklılık | Ayar gerekir mi? | Doğruluk |
|---|---|---|---|
| Yok (bütün fotoğraf) | - | - | %66,9 |
| Sabit (Binary) | Düşük | Evet, elle | %61,6 |
| Binary INV (ters) | Düşük | Evet, elle | %60,2 |
| Otsu | Orta | Hayır | %47,6 |
| Adaptif ortalama | Yüksek | Blok boyutu ve C | %64,9 |

### Tablo 4 — Morfoloji

| Yöntem | Etkisi | Doğruluk |
|---|---|---|
| Yok | - | %61,6 |
| Aşındırma | Beyaz bölgeleri inceltir | %59,9 |
| Genişletme | Beyaz bölgeleri kalınlaştırır | %61,6 |
| Açma | Gürültü noktalarını siler | %61,6 |
| Kapama | Delikleri doldurur | %61,6 |
| Açma + Kapama | İkisi birden | %61,6 |

### Tablo 5 — Kontrast / parlaklık

| Yöntem | Kontrast artışı | Görsel doğallık | Doğruluk |
|---|---|---|---|
| Yok | - | - | %61,6 |
| Histogram eşitleme | Çok yüksek | Düşük | %52,9 |
| CLAHE | Dengeli | Yüksek | %61,0 |
| Gamma 0,5 (parlatma) | - | Orta | %56,0 |
| Gamma 2 (koyulaştırma) | - | Orta | %53,5 |

### Tablo 6 — Kenar bilgisi (Yöntem B)

| Özellik | Doğruluk |
|---|---|
| Sadece renk histogramı | %78,0 |
| Renk + Sobel kenar yönü histogramı | %78,8 |

### Tablo 7 — Karar kuralı

| Yöntem | Ayar | Doğruluk |
|---|---|---|
| A - renk aralığı | 12 ton parçası | %47,4 |
| A - renk aralığı | 18 ton parçası | %40,4 |
| A - renk aralığı | 36 ton parçası | %61,6 |
| A - renk aralığı | 60 ton parçası | %57,4 |
| A - renk aralığı | 90 ton parçası | %61,8 |
| B - referans histogram | korelasyon | %67,7 |
| B - referans histogram | ki-kare | %36,5 |
| B - referans histogram | kesisim | %74,1 |
| B - referans histogram | bhattacharyya | %78,0 |

### Tablo 8 — Test kümesi (359 fotoğraf)

| Yöntem | Doğruluk | Süre / fotoğraf | Eğitim |
|---|---|---|---|
| Klasik A — renk aralığı (varsayılan) | %60,2 | 0.8 ms (CPU) | Yok (aralıklar bir kez ölçülür) |
| Klasik B — referans histogram | %78,0 | - | Yok (6 referans histogram) |
| Klasik — seçilen en iyi (B - en iyi) | %78,0 | - | - |
| YOLOv8n | (YOLO notebook'undan) | (YOLO notebook'undan) | Gerekir (GPU) |

### Tablo 9 — Zor koşullar (test)

| Koşul | Klasik A | Klasik B | Klasik en iyi | YOLOv8 |
|---|---|---|---|---|
| normal | %60,2 | %78,0 | %78,0 |  |
| karanlik | %57,9 | %65,2 | %65,2 |  |
| parlak | %57,4 | %42,6 | %42,6 |  |
| bulanik | %59,9 | %78,0 | %78,0 |  |
| gurultulu | %60,7 | %76,0 | %76,0 |  |
| donmus | %59,9 | %76,9 | %76,9 |  |

### Tablo 10 — Kupür bazında başarı (test, seçilen en iyi)

| 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|
| 42/61 | 37/62 | 48/60 | 57/60 | 52/58 | 44/58 |

