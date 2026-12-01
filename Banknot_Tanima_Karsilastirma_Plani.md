# Görüntü İşleme Teknikleriyle Banknot Tanıma ve Para Sayma
## Klasik Yöntem ile YOLO Karşılaştırması — Rapor ve Kod Planı

> Bu belge, projenin raporunda **neler olacağını**, **hangi kıyasların yapılacağını** ve bunların **kodunu** anlatır.
> Her kod bloğunun üstünde, o kodun **hocanın ders notlarında nerede işlendiği** yazar.
> Kodlar gerçek Türk Lirası fotoğrafları üzerinde çalıştırılıp test edildi. Tablolardaki sayılar uydurma değil, **ölçülmüş** sonuçlardır.

### Kısa özet: deneylerden çıkan en önemli 5 sonuç

| # | Bulgu |
|---|---|
| 1 | **Adaptif eşikleme**, sabit eşikten daha iyi (%92,8 ve %90,0). En iyi klasik ayar: adaptif eşik + k = 3 → **%95,6** |
| 2 | **Otsu**, maske kullanmamaktan bile kötü (%85,0) |
| 3 | **Histogram eşitleme ve CLAHE bu problemde doğruluğu düşürdü** (%88,3), çünkü maskeye karanlık zemini de sokuyor |
| 4 | **Parlak fotoğrafta klasik yöntem çöküyor** (%31,1), YOLO %96,7'de kalıyor |
| 5 | **Gürültülü fotoğrafta YOLO çöküyor** (%58,3), klasik yöntem daha iyi kalıyor (%77,8). Sebep: klasik yöntemdeki Gaussian Blur |

---

## İçindekiler

0. [Ders notu etiketleri nasıl okunur?](#0-ders-notu-etiketleri-nasıl-okunur)
1. [Projenin amacı](#1-projenin-amacı)
2. [Veri seti](#2-veri-seti)
3. [Raporun bölümleri (iskelet)](#3-raporun-bölümleri-iskelet)
4. [Ortak kodlar (her deneyde kullanılır)](#4-ortak-kodlar)
5. [Klasik yöntem adım adım](#5-klasik-yöntem-adım-adım)
6. [Kıyas deneyleri (görüntü işleme teknikleri)](#6-kıyas-deneyleri)
7. [YOLO yöntemi](#7-yolo-yöntemi)
8. [Klasik yöntem ile YOLO karşılaştırması](#8-klasik-yöntem-ile-yolo-karşılaştırması)
9. [Para sayma (kasa) ve kamera modu](#9-para-sayma-kasa-ve-kamera-modu)
10. [Raporun sonuç tabloları](#10-raporun-sonuç-tabloları)
11. [Ders notu eşleşme tablosu](#11-ders-notu-eşleşme-tablosu)
12. [Yapılacaklar listesi](#12-yapılacaklar-listesi)

---

## 0. Ders notu etiketleri nasıl okunur?

Ders notları 4 bölümden (klasörden) oluşur. Her bölümün içinde numaralı konular (notebook'lar) vardır:

| Bölüm | Klasör adı | Konular (notebook'lar) |
|---|---|---|
| **1. Bölüm** | `1. Image Numpy Basics` | 1. Image Basics · 2. Numpy and Image Assessment |
| **2. Bölüm** | `2. Image Basics with OpenCV` | 1. ImageBasics OpenCV · 2. Opening Image · 3. Drawing On Image · 5. Assessment · Mouse ile dikdörtgen çizme · Multiple Event çizme |
| **3. Bölüm** | `3. Image Processing` | 1. Color Spaces · 2. Blending/Pasting · 3. Thresholding · 4. Blurring/Smoothing · 5. Morphological Operators · 6. Gradients · 7. Histograms/Equalization · 8. Assessment |
| **4. Bölüm** | `4. Videos with Python and Open CV` | 1. Connecting to Camera · 2. Using Video Files · 3. Drawing on Video · 4. Assessment |

Kodların üstündeki etiketler şu şekildedir:

```
# 📘 DERS NOTU: 3. Bölüm (Image Processing) › 5. Konu (Morphological Operators) › Hücre 11
```

- **Hücre numarası**, Jupyter'de notebook'un en üstünden aşağı doğru sayılır. Yazı (markdown) hücreleri de sayılır.
- `⚠️ DERS DIŞI EK` etiketli kodlar ders notlarında yoktur. Konunun doğal devamı olarak eklenmiştir ve raporda böyle belirtilmelidir.

---

## 1. Projenin amacı

Fotoğraftaki Türk Lirası banknotunun **kupürünü** (5, 10, 20, 50, 100, 200 TL) tanımak; birden fazla banknot verildiğinde **adetlerini** ve **toplam tutarı** hesaplamak.

Aynı problem iki yolla çözülür ve karşılaştırılır:

| | **Klasik yöntem** (ders notları) | **YOLO** (derin öğrenme) |
|---|---|---|
| Fikir | Banknotu **renginden** tanımak: maskeli HSV histogramı + kNN | Hazır bir sinir ağını banknot fotoğraflarıyla yeniden eğitmek |
| Kim karar veriyor? | Bizim yazdığımız kurallar (eşik, maske, histogram) | Ağın eğitimde öğrendiği özellikler |
| Eğitim | Gerekmez | Gerekir (GPU ile birkaç dakika) |
| Ders notlarıyla ilişkisi | Tamamen ders notlarındaki fonksiyonlar | Ders dışı, karşılaştırma için |

Raporun ana sorusu:

> **"Ders notlarındaki görüntü işleme teknikleri, derin öğrenmeye göre ne kadar başarılı? Hangi teknik sonucu ne kadar etkiliyor?"**

---

## 2. Veri seti

- **Kaynak:** TurkishBanknoteDataset — `github.com/ozgurshn/TurkishBanknoteDataset`
- **İçerik:** Telefonla, elde tutularak, farklı zemin ve ışıklarda çekilmiş **gerçek** banknot fotoğrafları (224×224 piksel).
- **Klasör yapısı:** `gercek_veri/train/<kupür>/` ve `gercek_veri/test/<kupür>/`. Klasör adı, fotoğrafın doğru etiketidir.

| Kupür | 5 TL | 10 TL | 20 TL | 50 TL | 100 TL | 200 TL | Toplam |
|---|---|---|---|---|---|---|---|
| Eğitim | 120 | 120 | 121 | 120 | 120 | 120 | **721** |
| Test | 30 | 30 | 30 | 30 | 30 | 30 | **180** |

> **Raporda belirtilmesi gereken iki not:**
> 1. Veri setinin lisans dosyası yoktur. Yalnızca ders projesi amacıyla kullanıldı ve kaynağı belirtildi.
> 2. Eğitim ve test fotoğrafları aynı çekim oturumlarından gelir (aynı eller, aynı zeminler). Bu yüzden sonuçlar, tamamen yeni bir ortamda çekilecek fotoğraflara göre **iyimserdir**.

---

## 3. Raporun bölümleri (iskelet)

Grup 7 raporunun yapısı örnek alındı. Ondan farkı: kıyaslar **göz kararı** ("Yüksek / Orta / Düşük") değil, **doğruluk yüzdesiyle ölçülerek** yapılır.

| # | Bölüm | İçerik | Görseller |
|---|---|---|---|
| — | Kapak, Özet, İçindekiler, Kısaltmalar | Özet: amaç, iki yöntem, ana sonuçlar (%90,0 ve %99,4) | — |
| 1 | Projenin Amacı ve Kapsamı | Bölüm 1'deki tablo | Her kupürden bir fotoğraf |
| 2 | Veri Seti | Bölüm 2'deki tablo ve notlar | Örnek fotoğraf ızgarası |
| 3 | Klasik Yöntem Adım Adım | Okuma → Blur → HSV → Eşik → Morfoloji → Histogram → kNN | Her adımın önce/sonra görseli |
| 4 | Görüntü İşleme Tekniklerinin Kıyası | Deney 1–7: renk uzayı, blur, eşik, morfoloji, kontrast, kenar, k değeri | Her deney için görsel + tablo |
| 5 | YOLO Yöntemi | Transfer öğrenme, eğitim eğrileri, tahmin | Eğitim grafiği, olasılık grafiği |
| 6 | Klasik ile YOLO Karşılaştırması | Doğruluk, karışıklık matrisi, kupür bazında başarı, zor koşullar (Deney 8), hız | Matrisler, çubuk grafikler, hatalı örnekler |
| 7 | Para Sayma Uygulaması | 8 banknotluk kasa örneği, kamera modu | Kasa görseli, ekran görüntüsü |
| 8 | Sonuç ve Senaryoların Kıyası | Grup 7 tarzı özet tabloları (Bölüm 10) | Tablolar |
| 9 | Kaynakça | Veri seti, OpenCV, Ultralytics, ders notları | — |
| Ek | Ders Notu Eşleşmeleri | Bölüm 11'deki tablo | — |

---

## 4. Ortak kodlar

### 4.1 Kütüphaneler

```python
# 📘 DERS NOTU: 3. Bölüm (Image Processing) › 5. Konu (Morphological Operators) › Hücre 4
import cv2
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

import os      # klasördeki dosyaları listelemek için
import time    # süre ölçmek için
```

### 4.2 Görüntüyü ekrana basma fonksiyonu (hocanın fonksiyonu)

```python
# 📘 DERS NOTU: 3. Bölüm (Image Processing) › 8. Konu (Assessment) › Hücre 6
#              (aynı fonksiyon 4. Konu Blurring ve 5. Konu Morphological'da da var)
def display_img(img,cmap=None):
    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111)
    ax.imshow(img,cmap)
```

### 4.3 Fotoğrafları okuma

```python
# 📘 DERS NOTU: 2. Bölüm (Image Basics with OpenCV) › 1. Konu (ImageBasics OpenCV) › Hücre 4 (cv2.imread)
kupurler = ['5','10','20','50','100','200']

egitim_img = []
egitim_etiket = []
for kupur in kupurler:
    for dosya in sorted(os.listdir('gercek_veri/train/'+kupur)):
        egitim_img.append(cv2.imread('gercek_veri/train/'+kupur+'/'+dosya))
        egitim_etiket.append(kupur)       # klasör adı = doğru kupür

test_img = []
test_etiket = []
for kupur in kupurler:
    for dosya in sorted(os.listdir('gercek_veri/test/'+kupur)):
        test_img.append(cv2.imread('gercek_veri/test/'+kupur+'/'+dosya))
        test_etiket.append(kupur)

print('Eğitim:',len(egitim_img),' Test:',len(test_img))   # Eğitim: 721  Test: 180
```

### 4.4 Ana özellik fonksiyonu (bütün deneyler bunu kullanır)

Her adımı bir **ayar** ile değiştirebilen tek bir fonksiyon. Böylece "sadece blur'u değiştir, gerisi aynı kalsın" gibi adil kıyaslar yapılır.

```python
def ozellik(img, blur='gaussian', uzay='HSV', esik='sabit', morf='open', kontrast='yok'):

    # ---- 1) BULANIKLAŞTIRMA ----
    # 📘 DERS NOTU: 3. Bölüm › 4. Konu (Blurring/Smoothing) › Hücre 19 (blur), 23 (Gaussian), 25 (median), 31 (bilateral)
    if blur == 'gaussian':
        img = cv2.GaussianBlur(img,(5,5),0)
    elif blur == 'ortalama':
        img = cv2.blur(img,(5,5))
    elif blur == 'median':
        img = cv2.medianBlur(img,5)
    elif blur == 'bilateral':
        img = cv2.bilateralFilter(img,9,75,75)

    # ---- 2) RENK UZAYI ----
    # 📘 DERS NOTU: 3. Bölüm › 1. Konu (Color Spaces) › Hücre 7 (HSV), Hücre 8 (HLS)
    # 📘 DERS NOTU: 1. Bölüm › 1. Konu (Image Basics) › Hücre 14-16 (kanala [:,:,i] ile erişim)
    if uzay == 'HSV':
        renkli = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        s = renkli[:,:,1]
        v = renkli[:,:,2]
    elif uzay == 'HLS':
        renkli = cv2.cvtColor(img,cv2.COLOR_BGR2HLS)
        s = renkli[:,:,2]     # HLS'de doygunluk 2. kanal
        v = renkli[:,:,1]     # HLS'de parlaklık 1. kanal
    else:   # BGR
        renkli = img.copy()
        hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        s = hsv[:,:,1]
        v = hsv[:,:,2]

    # ---- 3) KONTRAST İYİLEŞTİRME (parlaklık kanalına) ----
    # 📘 DERS NOTU: 3. Bölüm › 7. Konu (Histograms/Equalization) › Hücre 37 (equalizeHist), 41 (HSV'de V kanalı), 46 (CLAHE)
    if kontrast == 'esitleme':
        v = cv2.equalizeHist(v)
    elif kontrast == 'clahe':
        clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
        v = clahe.apply(v)

    # ---- 4) EŞİKLEME -> MASKE ----
    # 📘 DERS NOTU: 3. Bölüm › 3. Konu (Thresholding) › Hücre 8 (THRESH_BINARY), Hücre 19 (adaptiveThreshold)
    # 📘 DERS NOTU: 3. Bölüm › 7. Konu (Histograms) › Hücre 28 (bitwise_and ile maske)
    if esik == 'yok':
        mask = np.ones(s.shape,dtype=np.uint8)*255          # bütün fotoğraf
    elif esik == 'sabit':
        ret, th_s = cv2.threshold(s,34,255,cv2.THRESH_BINARY)   # renkli yerler
        ret, th_v = cv2.threshold(v,59,255,cv2.THRESH_BINARY)   # karanlık olmayan yerler
        mask = cv2.bitwise_and(th_s,th_v)
    elif esik == 'otsu':
        # ⚠️ DERS DIŞI EK: THRESH_OTSU ders notlarında yok (eşiği otomatik seçer)
        ret, mask = cv2.threshold(s,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    elif esik == 'adaptif':
        mask = cv2.adaptiveThreshold(s,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,51,-5)

    # ---- 5) MORFOLOJİ ----
    # 📘 DERS NOTU: 3. Bölüm › 5. Konu (Morphological Operators) › Hücre 6 (erode), Hücre 11 (MORPH_OPEN), Hücre 12 (MORPH_CLOSE)
    kernel = np.ones((3,3),dtype=np.uint8)
    if morf == 'erode':
        mask = cv2.erode(mask,kernel,iterations=1)
    elif morf == 'dilate':
        mask = cv2.dilate(mask,kernel,iterations=1)
    elif morf == 'open':
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    elif morf == 'close':
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    elif morf == 'open_close':
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)

    if cv2.countNonZero(mask) < 200:      # maske neredeyse boşsa bütün fotoğrafı kullan
        mask = None

    # ---- 6) MASKELİ HİSTOGRAM ----
    # 📘 DERS NOTU: 3. Bölüm › 7. Konu (Histograms) › Hücre 9 (calcHist), Hücre 28-30 (maske ile histogram)
    if uzay == 'BGR':
        hist = cv2.calcHist([renkli],[0,1,2],mask,[8,8,8],[0,256,0,256,0,256])
    elif uzay == 'HLS':
        hist = cv2.calcHist([renkli],[0,2],mask,[30,4],[0,180,35,256])
    else:
        hist = cv2.calcHist([renkli],[0,1],mask,[30,4],[0,180,35,256])
    hist = hist / hist.sum()     # büyük-küçük fotoğraflar karşılaştırılabilsin
    return hist
```

### 4.5 kNN ve doğruluk ölçme

```python
# ⚠️ DERS DIŞI EK: compareHist ve kNN ders notlarında yok.
#    Histogram konusunun (3. Bölüm › 7. Konu) doğal devamı olarak eklendi.
def knn_tahmin(hist, egitim_hist, k=5):
    uzakliklar = []
    for i in range(len(egitim_hist)):
        uzakliklar.append(cv2.compareHist(hist,egitim_hist[i],cv2.HISTCMP_BHATTACHARYYA))
    en_yakinlar = np.argsort(uzakliklar)[:k]           # en küçük k uzaklık
    oylar = [egitim_etiket[i] for i in en_yakinlar]
    return max(oylar,key=oylar.count)                  # beraberlikte en yakın komşu kazanır


def dogruluk_olc(k=5, test_resimleri=None, **ayar):
    if test_resimleri is None:
        test_resimleri = test_img
    egitim_hist = [ozellik(img,**ayar) for img in egitim_img]
    dogru = 0
    for i in range(len(test_resimleri)):
        tahmin = knn_tahmin(ozellik(test_resimleri[i],**ayar),egitim_hist,k)
        if tahmin == test_etiket[i]:
            dogru = dogru + 1
    return 100*dogru/len(test_resimleri)

# Örnek kullanım:
# dogruluk_olc()                    -> varsayılan ayarlar (Gaussian, HSV, sabit eşik, açma)
# dogruluk_olc(blur='median')       -> sadece blur değişti, gerisi aynı
```

---

## 5. Klasik yöntem adım adım

Raporun 3. bölümü. Tek bir fotoğraf (test/100 klasöründen) adım adım işlenir ve **her adımın görseli** rapora konur.

### Adım 1 — Fotoğrafı okuma ve RGB'ye çevirme

**Neden?** OpenCV fotoğrafı BGR sırasıyla okur. matplotlib RGB beklediği için çevirmezsek renkler ters görünür (kırmızı banknot mavi görünür).

```python
# 📘 DERS NOTU: 2. Bölüm › 1. Konu (ImageBasics OpenCV) › Hücre 4 (imread), Hücre 10 (BGR2RGB)
dosya = sorted(os.listdir('gercek_veri/test/100'))[13]
img = cv2.imread('gercek_veri/test/100/'+dosya)
img_show = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
display_img(img_show)
```

### Adım 2 — Gaussian Blur

**Neden?** Banknot desenleri ve kamera gürültüsü maskede küçük delikler oluşturur. Hafif bulanıklaştırma bunları yumuşatır, rengi korur.

```python
# 📘 DERS NOTU: 3. Bölüm › 4. Konu (Blurring/Smoothing) › Hücre 23
blur = cv2.GaussianBlur(img,(5,5),0)
display_img(cv2.cvtColor(blur,cv2.COLOR_BGR2RGB))
```

### Adım 3 — HSV ve kanallar

**Neden?** HSV'de rengin **tonu** (H) parlaklıktan (V) ayrıdır. Kupürler farklı renklerde basıldığı için H kanalı kupürü ayırt eder.

```python
# 📘 DERS NOTU: 3. Bölüm › 1. Konu (Color Spaces) › Hücre 7
# 📘 DERS NOTU: 1. Bölüm › 1. Konu (Image Basics) › Hücre 14-16 (kanal ayırma)
hsv = cv2.cvtColor(blur,cv2.COLOR_BGR2HSV)
h = hsv[:,:,0]
s = hsv[:,:,1]
v = hsv[:,:,2]
display_img(h,cmap='hsv')
display_img(s,cmap='gray')
display_img(v,cmap='gray')
```

### Adım 4 — Eşikleme ile maske

**Neden?** Histogramı yalnızca **renkli** bölgelerden almak istiyoruz. S eşiği gri/beyaz zemini, V eşiği karanlık gölgeyi atar.

```python
# 📘 DERS NOTU: 3. Bölüm › 3. Konu (Thresholding) › Hücre 8
# 📘 DERS NOTU: 3. Bölüm › 7. Konu (Histograms) › Hücre 28 (bitwise_and)
ret, th_s = cv2.threshold(s,34,255,cv2.THRESH_BINARY)
ret, th_v = cv2.threshold(v,59,255,cv2.THRESH_BINARY)
mask = cv2.bitwise_and(th_s,th_v)
display_img(mask,cmap='gray')
```

### Adım 5 — Morfolojik açma

**Neden?** Maskedeki tek tek beyaz noktalar (gürültü) histogramı bozar. Açma (önce aşındırma, sonra genişletme) küçük noktaları siler, büyük bölgeleri korur.

```python
# 📘 DERS NOTU: 3. Bölüm › 5. Konu (Morphological Operators) › Hücre 11
kernel = np.ones((3,3),dtype=np.uint8)
opening = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
masked_img = cv2.bitwise_and(img_show,img_show,mask=opening)
display_img(masked_img)
```

### Adım 6 — Maskeli histogram

**Neden?** Histogram, banknotun yerinden, açısından ve boyutundan bağımsızdır. 120 sayılık bir "renk parmak izi" oluşturur.

```python
# 📘 DERS NOTU: 3. Bölüm › 7. Konu (Histograms) › Hücre 9 (calcHist), Hücre 15 (renk renk çizme döngüsü)
hist_h = cv2.calcHist([hsv],channels=[0],mask=opening,histSize=[180],ranges=[0,180])
plt.plot(hist_h)
plt.title('H (renk tonu) histogramı')

hist = cv2.calcHist([hsv],[0,1],opening,[30,4],[0,180,35,256])   # 2 boyutlu H x S
hist = hist / hist.sum()
```

### Adım 7 — kNN ile karar

**Neden?** "Ortalama 20 TL" histogramı farklı zemin ve ışıktaki bütün 20 TL'leri temsil edemez. kNN, test fotoğrafına **en çok benzeyen gerçek örneklere** bakar.

```python
# ⚠️ DERS DIŞI EK (compareHist, kNN)
egitim_hist = [ozellik(foto) for foto in egitim_img]
tahmin = knn_tahmin(ozellik(img),egitim_hist,k=5)
print('Tahmin:',tahmin,'TL')
```

### Adım 8 — Sonucu fotoğrafa yazma

```python
# 📘 DERS NOTU: 2. Bölüm › 3. Konu (Drawing On Image) › Hücre 6 (rectangle), Hücre 12 (putText)
sonuc = img_show.copy()
cv2.rectangle(sonuc,pt1=(5,5),pt2=(218,218),color=(0,255,0),thickness=3)
cv2.putText(sonuc,text=tahmin+' TL',org=(15,40),fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.2,color=(0,255,0),thickness=3)
display_img(sonuc)
```

---

## 6. Kıyas deneyleri

Raporun 4. bölümü, projenin **en çok ders konusu kullanan** kısmı.

**Kural:** Her deneyde **yalnızca bir adım** değiştirilir, diğer adımlar varsayılan kalır (Gaussian, HSV, sabit eşik, açma, kontrast yok, k = 5). Böylece doğruluktaki fark, sadece o adımdan kaynaklanır.

Her deney için rapora konacaklar:
1. Aynı fotoğrafta yöntemlerin **yan yana görseli** (Grup 7'deki gibi)
2. **Doğruluk tablosu** (180 test fotoğrafı)
3. **Yorum**: hangisi neden daha iyi?

---

### Deney 1 — Renk uzayı: BGR, HLS ve HSV

**Soru:** Kupürleri ayırmak için hangi renk uzayı en iyisi?

```python
# 📘 DERS NOTU: 3. Bölüm › 1. Konu (Color Spaces) › Hücre 6 (RGB), Hücre 7 (HSV), Hücre 8 (HLS)
for uzay in ['BGR','HLS','HSV']:
    print(uzay, dogruluk_olc(uzay=uzay))
```

Görsel için (aynı fotoğrafın üç uzayda kanalları):

```python
hls = cv2.cvtColor(img,cv2.COLOR_BGR2HLS)
hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
display_img(hls[:,:,0],cmap='hsv')     # HLS - H
display_img(hsv[:,:,0],cmap='hsv')     # HSV - H
```

| Renk uzayı | Histogram | Doğruluk |
|---|---|---|
| BGR | B × G × R (8×8×8) | %88,9 |
| HLS | H × S (30×4) | %83,9 |
| HSV | H × S (30×4) | **%90,0** |

**Raporda yorum:** HSV en iyi sonucu verdi (%90,0). BGR yakın kaldı (%88,9), ama BGR'de parlaklık üç kanala karışık olduğu için aynı banknot farklı ışıkta farklı histogram verir. HLS en düşük (%83,9): HLS'de doygunluk açık renkli bölgelerde farklı hesaplandığı için soluk banknotların (özellikle 5 TL) renk bilgisi zayıflıyor. **Sonuç: rengi parlaklıktan ayıran HSV bu problem için en uygun uzay.**

---

### Deney 2 — Bulanıklaştırma türleri

**Soru:** Hangi blur, maskeyi ve histogramı en iyi temizliyor?

```python
# 📘 DERS NOTU: 3. Bölüm › 4. Konu (Blurring/Smoothing)
#              Hücre 19 (cv2.blur), Hücre 23 (GaussianBlur), Hücre 25 (medianBlur), Hücre 31 (bilateralFilter)
for b in ['yok','ortalama','gaussian','median','bilateral']:
    print(b, dogruluk_olc(blur=b))
```

Görsel için:

```python
blur1 = cv2.blur(img,(5,5))
blur2 = cv2.GaussianBlur(img,(5,5),0)
blur3 = cv2.medianBlur(img,5)
blur4 = cv2.bilateralFilter(img,9,75,75)
display_img(cv2.cvtColor(blur4,cv2.COLOR_BGR2RGB))   # her biri için ayrı ayrı
```

| Blur | Kenar koruma | Doğruluk |
|---|---|---|
| Yok | — | %87,8 |
| Ortalama (`cv2.blur`) | Düşük | %89,4 |
| Gaussian | Düşük-Orta | **%90,0** |
| Median | Orta | %89,4 |
| Bilateral | Yüksek | **%90,0** |

**Raporda yorum:** Hiç blur kullanmamak en kötü sonucu verdi (%87,8). Gaussian ve Bilateral en iyi (%90,0). Fark küçük (en fazla 4 fotoğraf), çünkü fotoğraflar zaten küçük (224×224) ve az gürültülü. **Blur'un asıl faydası Deney 8'deki gürültülü fotoğraflarda ortaya çıkıyor.**

---

### Deney 3 — Eşikleme (maske) türleri

**Soru:** Banknotu zeminden en iyi hangi eşikleme ayırıyor?

```python
# 📘 DERS NOTU: 3. Bölüm › 3. Konu (Thresholding) › Hücre 8 (BINARY), Hücre 19 (ADAPTIVE_THRESH_MEAN_C)
# ⚠️ DERS DIŞI EK: THRESH_OTSU
for e in ['yok','sabit','otsu','adaptif']:
    print(e, dogruluk_olc(esik=e))
```

Görsel için:

```python
ret, th1 = cv2.threshold(s,34,255,cv2.THRESH_BINARY)
ret, th2 = cv2.threshold(s,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
th3 = cv2.adaptiveThreshold(s,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,51,-5)
display_img(th1,cmap='gray')
display_img(th2,cmap='gray')
display_img(th3,cmap='gray')
```

| Eşik | Açıklama | Doğruluk |
|---|---|---|
| Yok (bütün fotoğraf) | Zemin ve el de histograma girer | %85,6 |
| Sabit (S > 34 ve V > 59) | Elle seçilmiş eşik | %90,0 |
| Otsu (S kanalı) | Eşiği otomatik seçer | %85,0 |
| Adaptif ortalama | Her bölge için ayrı eşik | **%92,8** |

**Raporda yorum:** Maske kullanmamak doğruluğu %85,6'ya düşürdü; yani zemini ve eli histogramdan atmak gerçekten işe yarıyor. **Otsu (%85,0) maskesizden bile kötü:** her fotoğraf için tek bir eşik seçtiği için renkli zeminli fotoğraflarda banknotun soluk kısımlarını atıyor. **En iyisi adaptif eşik (%92,8):** her bölgeyi kendi çevresine göre değerlendirdiği için ışık farkından etkilenmiyor ve banknotun çevresinden daha doygun desenli kısımlarını seçiyor. Parametreler: blok boyutu 51, C = -5 (çevresinin ortalamasından 5 birim daha doygun pikseller seçilir).

---

### Deney 4 — Morfolojik işlemler

**Soru:** Maskeyi temizlemek için hangi morfolojik işlem en iyisi?

```python
# 📘 DERS NOTU: 3. Bölüm › 5. Konu (Morphological Operators)
#              Hücre 6 (erode), Hücre 11 (MORPH_OPEN), Hücre 12 (MORPH_CLOSE)
for m in ['yok','erode','dilate','open','close','open_close']:
    print(m, dogruluk_olc(morf=m))
```

Görsel için (morfolojik gradyan da gösterilir, banknotun sınırını çizer):

```python
# 📘 DERS NOTU: 3. Bölüm › 6. Konu (Gradients) › Hücre 12 (MORPH_GRADIENT)
kernel = np.ones((3,3),dtype=np.uint8)
erosion  = cv2.erode(mask,kernel,iterations=1)
dilation = cv2.dilate(mask,kernel,iterations=1)
opening  = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
closing  = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
gradient = cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,kernel)
display_img(gradient,cmap='gray')
```

| Morfoloji | Ne yapar? | Doğruluk |
|---|---|---|
| Yok | — | %88,9 |
| Aşındırma (erode) | Beyaz bölgeleri inceltir | %89,4 |
| Genişletme (dilate) | Beyaz bölgeleri kalınlaştırır | **%90,0** |
| Açma (open) | Küçük beyaz noktaları siler | **%90,0** |
| Kapama (close) | Küçük siyah delikleri doldurur | %88,9 |
| Açma + kapama | İkisi birden | **%90,0** |

**Raporda yorum:** Farklar küçük (%88,9–%90,0). Açma ve genişletme en iyi sonucu verdi. **Kapama tek başına kullanılınca düştü (%88,9):** gürültü noktalarını silmek yerine birleştirip büyüttüğü için. Morfolojinin faydası, maske gürültülü olduğunda (Deney 8) daha belirgin.

---

### Deney 5 — Kontrast iyileştirme: Histogram eşitleme ve CLAHE

**Soru:** Karanlık/parlak fotoğraflarda kontrastı düzeltmek doğruluğu artırır mı?

```python
# 📘 DERS NOTU: 3. Bölüm › 7. Konu (Histograms/Equalization)
#              Hücre 37 (equalizeHist), Hücre 41 (HSV'de V kanalına eşitleme), Hücre 46 (CLAHE)
for c in ['yok','esitleme','clahe']:
    print(c, dogruluk_olc(kontrast=c))
```

Görsel için:

```python
hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
hsv_eq = hsv.copy()
hsv_eq[:,:,2] = cv2.equalizeHist(hsv[:,:,2])
clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
hsv_cl = hsv.copy()
hsv_cl[:,:,2] = clahe.apply(hsv[:,:,2])
display_img(cv2.cvtColor(hsv_eq,cv2.COLOR_HSV2RGB))
display_img(cv2.cvtColor(hsv_cl,cv2.COLOR_HSV2RGB))
```

| Kontrast | Doğruluk |
|---|---|
| Yok | **%90,0** |
| Histogram eşitleme | %88,3 |
| CLAHE | %88,3 |

**Raporda yorum:** **Şaşırtıcı sonuç: hem histogram eşitleme hem CLAHE doğruluğu düşürdü (%90,0 → %88,3).** Neden: histogram H ve S kanallarından alınıyor; V kanalı sadece maskede (V > 59) kullanılıyor. V'yi eşitlemek, karanlık zemini de 59'un üzerine çıkarıp maskeye sokuyor. **Ders: her iyileştirme her probleme yaramaz; nereye uygulandığı önemlidir.** Kontrast iyileştirme, renk değil parlaklık kullanan problemlerde (ör. belge tarama) işe yarar.

---

### Deney 6 — Renge kenar bilgisi eklemek (Sobel)

**Soru:** Sadece renk yerine **renk + desen** kullanırsak doğruluk artar mı?

Fikir: Sobel ile her pikselde kenarın **yönü** ve **gücü** bulunur. Kenar yönlerinin histogramı, banknotun desenini ve rakam çizgilerini özetler. Renk uzaklığına kenar uzaklığı da eklenir.

```python
# 📘 DERS NOTU: 3. Bölüm › 6. Konu (Gradients) › Hücre 6 (Sobel x), Hücre 7 (Sobel y), Hücre 8 (Laplacian)
def kenar_histogrami(img):
    gri = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gri,cv2.CV_64F,1,0,ksize=3)
    sobel_y = cv2.Sobel(gri,cv2.CV_64F,0,1,ksize=3)
    buyukluk = np.sqrt(sobel_x**2 + sobel_y**2)            # kenarın gücü
    aci = np.arctan2(sobel_y,sobel_x)*180/np.pi % 180      # kenarın yönü (0-180 derece)
    k_hist, _ = np.histogram(aci,bins=18,range=(0,180),weights=buyukluk)
    k_hist = (k_hist / (k_hist.sum()+1e-9)).astype(np.float32)
    return k_hist

# İki uzaklık toplanır:
# uzaklik = renk_uzakligi + 0.5 * kenar_uzakligi
```

Görsel için:

```python
# 📘 DERS NOTU: 3. Bölüm › 6. Konu (Gradients) › Hücre 10 (addWeighted ile birleştirme)
gri = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
sobel_x = cv2.Sobel(gri,cv2.CV_64F,1,0,ksize=5)
sobel_y = cv2.Sobel(gri,cv2.CV_64F,0,1,ksize=5)
laplacian = cv2.Laplacian(gri,cv2.CV_64F)
blended = cv2.addWeighted(src1=sobel_x,alpha=0.5,src2=sobel_y,beta=0.5,gamma=0)
display_img(blended,cmap='gray')
```

| Özellik | Doğruluk |
|---|---|
| Sadece renk histogramı | **%90,0** |
| Renk + Sobel kenar yönü histogramı | %89,4 |

**Raporda yorum:** Sobel kenar bilgisi eklemek doğruluğu artırmadı (%89,4). İki sebep: (1) Kenar histogramı bütün fotoğraftan alınıyor, elin ve zeminin kenarları da giriyor. (2) Kenar yönleri banknotun açısına bağlı; aynı banknot farklı açıyla tutulunca histogramı değişiyor. **Deseni ve rakamı tanımak için daha gelişmiş özellikler gerekiyor; YOLO'nun üstünlüğü tam olarak burada.**

---

### Deney 7 — kNN'de komşu sayısı (k)

**Soru:** Kaç komşuya bakmak en iyisi?

```python
# ⚠️ DERS DIŞI EK (kNN)
for k in [1,3,5,7,9]:
    print(k, dogruluk_olc(k=k))
```

| k | 1 | 3 | 5 | 7 | 9 |
|---|---|---|---|---|---|
| Doğruluk | **%90,6** | %90,0 | %90,0 | %88,3 | %88,3 |

Karşılaştırma için: **"En yakın ortalama"** yöntemi (her kupürün ortalama histogramıyla karşılaştırma) **%56,1** verdi.

**Raporda yorum:** k = 1 en yüksek (%90,6), k = 3 ve 5 aynı (%90,0), k = 7 ve 9 düştü (%88,3). Büyük k, uzaktaki alakasız örnekleri de oylamaya katıyor. Eğitim ve test aynı çekimlerden geldiği için k = 1 burada iyi çalışıyor, ama yeni bir ortamda tek komşu daha riskli. **k = 3–5 dengeli seçim.**

---

## 7. YOLO yöntemi

Raporun 5. bölümü. **Tamamı ders dışıdır**, karşılaştırma için yapılır.

### 7.1 Eğitim (transfer öğrenme)

**Neden transfer öğrenme?** `yolo11n-cls` modeli ImageNet'teki milyonlarca fotoğrafla önceden eğitilmiştir; kenar, doku ve şekil görmeyi bilir. Biz sadece 6 kupüre uyarlarız. Bizim klasör yapımız (`train/<kupür>/`) YOLO'nun beklediği formatla aynı olduğu için etiketleme gerekmez.

```python
# ⚠️ DERS DIŞI: YOLO (ultralytics). Kurulum: pip install ultralytics
from ultralytics import YOLO

model = YOLO('yolo11n-cls.pt')                 # önceden eğitilmiş küçük model
model.train(data=os.path.abspath('gercek_veri'),
            epochs=30, imgsz=224, batch=32, workers=0,
            project='egitim', name='gercek_tl', exist_ok=True)
```

Eğitim grafiği için (`results.csv` dosyasından):

```python
import csv
epoch, egitim_kaybi, dogruluk = [], [], []
with open('egitim/gercek_tl/results.csv') as f:
    for satir in csv.DictReader(f):
        epoch.append(int(satir['epoch']))
        egitim_kaybi.append(float(satir['train/loss']))
        dogruluk.append(float(satir['metrics/accuracy_top1']))
plt.plot(epoch,egitim_kaybi,label='eğitim kaybı')
plt.plot(epoch,dogruluk,label='doğruluk')
plt.legend()
```

### 7.2 Tahmin

```python
model = YOLO('model/gercek_tl_yolo11n_cls.pt')
results = model(img,verbose=False)
tahmin = model.names[results[0].probs.top1]     # en yüksek olasılıklı kupür
guven  = float(results[0].probs.top1conf)       # ne kadar emin (0-1)
print(tahmin,'TL  güven:',round(guven,3))
```

### 7.3 Test doğruluğu

```python
dogru = 0
yolo_tahminler = []
for i in range(len(test_img)):
    r = model(test_img[i],verbose=False)[0]
    yolo_tahminler.append(model.names[r.probs.top1])
    if yolo_tahminler[-1] == test_etiket[i]:
        dogru = dogru + 1
print('YOLO doğruluk: %', round(100*dogru/len(test_img),1))     # %99,4
```

---

## 8. Klasik yöntem ile YOLO karşılaştırması

Raporun 6. bölümü.

### 8.1 Genel doğruluk

| Yöntem | Doğruluk (180 test) |
|---|---|
| Klasik — en yakın ortalama | %56,1 |
| Klasik — histogram + kNN (k = 5) | **%90,0** |
| Klasik — en iyi ayarlarla (Deney 1–7'nin en iyileri) | **%95,6** (adaptif eşik + k = 3) ⚠️ aşağıdaki nota bakın |
| YOLO11n-cls | **%99,4** |

> ⚠️ **Dürüstlük notu (raporda mutlaka yazılmalı):** %95,6'lık en iyi ayar, test fotoğraflarındaki sonuçlara bakılarak seçildi. Bu yüzden biraz iyimserdir. Doğru yöntem, eğitim verisinden ayrı bir **doğrulama (validation)** kümesi ayırıp ayarı onunla seçmek, test setini sadece en sonda bir kez kullanmaktır.

En iyi ayarı denemek için:

```python
for k in [1,3,5]:
    print('adaptif eşik, k =',k, dogruluk_olc(esik='adaptif',k=k))
# adaptif, k=1 -> %93,3   adaptif, k=3 -> %95,6   adaptif, k=5 -> %92,8
```

### 8.2 Karışıklık matrisi

Her iki yöntem için 6×6 tablo. Satır gerçek kupür, sütun tahmin. Köşegen doğrular, köşegen dışı hatalar.

```python
# 📘 DERS NOTU: 1. Bölüm › 1. Konu (Image Basics) › Hücre 23-25 (doğru/yanlış sayma mantığı)
matris = np.zeros((6,6),dtype=int)
for i in range(len(test_etiket)):
    satir = kupurler.index(test_etiket[i])
    sutun = kupurler.index(tahminler[i])
    matris[satir,sutun] = matris[satir,sutun] + 1

plt.imshow(matris,cmap='Blues')
for r in range(6):
    for c in range(6):
        plt.text(c,r,matris[r,c],ha='center',va='center')
plt.xticks(range(6),kupurler)
plt.yticks(range(6),kupurler)
plt.xlabel('Tahmin')
plt.ylabel('Gerçek')
```

Ölçülmüş kupür bazında başarı:

| Kupür | 5 TL | 10 TL | 20 TL | 50 TL | 100 TL | 200 TL |
|---|---|---|---|---|---|---|
| Klasik (kNN) | 21/30 | 27/30 | 29/30 | 28/30 | 30/30 | 27/30 |
| YOLO | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 29/30 |

**Yorum:** Klasik yöntem en çok soluk renkli **5 TL**'de zorlanıyor. Doygunluğu düşük olduğu için maske banknotu iyi yakalayamıyor, histogram ten ve zemin rengine kayıyor. YOLO'nun tek hatası bir 200 TL'yi 10 TL sanması.

### 8.3 Deney 8 — Zor koşullarda dayanıklılık

**Soru:** Fotoğraf karanlık, aşırı parlak, bulanık, gürültülü ya da döndürülmüş olursa iki yöntem ne kadar etkilenir?

Test fotoğrafları bilerek bozulur ve iki yöntem tekrar ölçülür. Bu deney, raporun **en ilginç kıyası** olur, çünkü klasik yöntemin hangi durumda neden çöktüğü görülür.

```python
# 📘 DERS NOTU: 1. Bölüm (NumPy) - piksel değerleriyle işlem, 3. Bölüm › 4. Konu (GaussianBlur)
def karart(img):
    return cv2.convertScaleAbs(img,alpha=0.5,beta=0)       # parlaklığı yarıya indir
def parlat(img):
    return cv2.convertScaleAbs(img,alpha=1.0,beta=80)      # her piksele 80 ekle
def bulaniklastir(img):
    return cv2.GaussianBlur(img,(9,9),0)
def gurultu(img):
    np.random.seed(0)
    g = np.random.normal(0,20,img.shape)                   # 📘 5. Konu (Morphological) › Hücre 8: rastgele gürültü ekleme
    return np.clip(img+g,0,255).astype(np.uint8)
def dondur(img):
    return cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)

kosullar = {'normal':None,'karanlik':karart,'parlak':parlat,
            'bulanik':bulaniklastir,'gurultulu':gurultu,'donmus':dondur}

for ad in kosullar:
    if kosullar[ad] is None:
        resimler = test_img
    else:
        resimler = [kosullar[ad](foto) for foto in test_img]
    klasik = dogruluk_olc(test_resimleri=resimler)
    # YOLO için 7.3'teki döngü 'resimler' ile tekrar çalıştırılır
    print(ad, klasik)
```

| Koşul | Klasik (kNN) | YOLO |
|---|---|---|
| Normal | %90,0 | %99,4 |
| Karanlık (×0,5) | %80,6 | %98,9 |
| Parlak (+80) | %31,1 | %96,7 |
| Bulanık (Gaussian 9×9) | %88,9 | %98,3 |
| Gürültülü (σ = 20) | %77,8 | %58,3 |
| 90° döndürülmüş | %90,0 | %98,3 |

**Raporda yorum:** Bu tablo raporun **en önemli bulgusu**:

- **Parlak fotoğraf klasik yöntemi çökertti (%31,1).** Her piksele 80 eklemek renkleri soluklaştırıyor (doygunluk düşüyor), S eşiği banknotu maskeden atıyor ve H tonu kayıyor. YOLO %96,7'de kaldı.
- **Karanlıkta** klasik %80,6'ya düştü, YOLO neredeyse etkilenmedi (%98,9).
- **Döndürme klasik yöntemi hiç etkilemedi (%90,0).** Histogram, renklerin *nerede* olduğuna bakmadığı için döndürmeden bağımsızdır. Bu, klasik yöntemin bir avantajı.
- **Sürpriz: gürültüde YOLO çöktü (%58,3), klasik yöntem daha iyi kaldı (%77,8).** YOLO eğitimde hiç gürültülü fotoğraf görmediği için şaşırıyor. Klasik yöntemde ise ilk adımdaki Gaussian Blur gürültüyü temizliyor. **Ders: derin öğrenme, eğitimde görmediği koşullarda beklenmedik şekilde başarısız olabilir.** Çözüm: YOLO eğitimine gürültülü fotoğraflar eklemek (augmentation).

### 8.4 Genel kıyas tablosu

| Ölçüt | Klasik yöntem | YOLO |
|---|---|---|
| Doğruluk | %90,0 | %99,4 |
| Eğitim | Gerekmez (histogramlar saniyeler içinde hesaplanır) | Gerekir (30 epoch, GPU'da birkaç dakika) |
| Donanım | Sıradan CPU | Eğitim için GPU önerilir |
| Hız | Birkaç milisaniye | Birkaç–birkaç on milisaniye |
| Açıklanabilirlik | Her adım görülür: maske, histogram, en yakın 5 komşu | Kara kutu; sadece olasılıklar |
| Neye bakıyor? | Sadece renk dağılımı | Renk + rakam + desen + portre |
| Zayıf nokta | Ten rengi, renkli zemin, soluk 5 TL, ışık değişimi | Eğitim verisine benzemeyen koşullar |
| Ders notlarıyla ilişki | Tamamen ders notları | Ders dışı |

### 8.5 Önemli ders: veri, modelden önemlidir

Projenin ilk denemesinde YOLO, bilgisayarda üretilmiş (sentetik) banknot görüntüleriyle eğitilmişti. O model gerçek fotoğraflarda **sadece %22** doğruluk verdi. Aynı model gerçek fotoğraflarla eğitilince **%99,4** oldu. Bu sonuç raporda mutlaka yer almalı.

---

## 9. Para sayma (kasa) ve kamera modu

Raporun 7. bölümü.

### 9.1 Kasa örneği

Test setinden rastgele 8 banknot seçilir, her yöntem tek tek tanıyıp toplar.

```python
np.random.seed(42)
kasa_sira = np.random.choice(180,8,replace=False)

toplam_gercek = 0
toplam_klasik = 0
adet = {}                                  # her kupürden kaç tane
for i in kasa_sira:
    tahmin = knn_tahmin(ozellik(test_img[i]),egitim_hist,k=5)
    toplam_gercek = toplam_gercek + int(test_etiket[i])
    toplam_klasik = toplam_klasik + int(tahmin)
    if tahmin in adet:
        adet[tahmin] = adet[tahmin] + 1
    else:
        adet[tahmin] = 1

print('Adetler:',adet)
print('Gerçek toplam:',toplam_gercek,'TL   Klasik:',toplam_klasik,'TL')
```

Ölçülmüş sonuç:

| | Toplam | Hata |
|---|---|---|
| Gerçek | 365 TL | — |
| Klasik (kNN) | 450 TL | 5 TL → 50 TL, 10 TL → 50 TL |
| YOLO | 365 TL | Yok |

**Yorum:** Para saymada tek bir yanlış kupür bile toplamı bozar. %90 doğruluk, gerçek bir kasa için yeterli değildir.

### 9.2 Kamera modu

**E** tuşu kameradaki banknotu kasaya ekler, **Q** tuşu çıkar.

```python
# 📘 DERS NOTU: 4. Bölüm › 1. Konu (Connecting to Camera) › Hücre 3 (VideoCapture döngüsü)
# 📘 DERS NOTU: 2. Bölüm › 3. Konu (Drawing On Image) › Hücre 12 (putText)
cap = cv2.VideoCapture(0)
toplam = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    kucuk = cv2.resize(frame,(224,224))
    tahmin = knn_tahmin(ozellik(kucuk),egitim_hist,k=5)

    cv2.putText(frame,'Kupur: '+tahmin+' TL',(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.putText(frame,'Toplam: '+str(toplam)+' TL',(20,80),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)
    cv2.imshow('Banknot Sayici',frame)

    tus = cv2.waitKey(1) & 0xFF
    if tus == ord('e'):
        toplam = toplam + int(tahmin)
    if tus == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
```

### 9.3 (İsteğe bağlı) Fare ile banknot bölgesi seçme

Kullanıcı fareyle banknotun etrafına dikdörtgen çizer; histogram sadece o bölgeden alınır. Ten rengi ve zemin sorununu azaltır, ek bir ders konusu katar.

```python
# 📘 DERS NOTU: 2. Bölüm › "Mouse_sürükleyerek_dikdörtgen" notebook'u › Hücre 1 (setMouseCallback)
cizim = False
x1, y1, x2, y2 = -1, -1, -1, -1

def dikdortgen_ciz(event,x,y,flags,param):
    global cizim, x1, y1, x2, y2
    if event == cv2.EVENT_LBUTTONDOWN:
        cizim = True
        x1, y1 = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        cizim = False
        x2, y2 = x, y
        cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)

cv2.namedWindow('Banknot sec')
cv2.setMouseCallback('Banknot sec',dikdortgen_ciz)
while True:
    cv2.imshow('Banknot sec',img)
    if cv2.waitKey(20) & 0xFF == 27:     # ESC ile çık
        break
cv2.destroyAllWindows()

secilen = img[min(y1,y2):max(y1,y2), min(x1,x2):max(x1,x2)]   # 📘 1. Bölüm: NumPy dilimleme
```

---

## 10. Raporun sonuç tabloları

Grup 7 raporundaki "Senaryoların Kıyası" tablolarının bizim projeye uyarlanmış hali. Grup 7'den farkı: **"Başarı Durumu"** sütununda göz kararı değil, ölçülmüş doğruluk yazar.

### Tablo 1 — Bulanıklaştırma

| Yöntem | Kenar koruma | Gürültü giderme | Doğruluk |
|---|---|---|---|
| Ortalama | Düşük | Orta | %89,4 |
| Gaussian | Düşük-Orta | Yüksek | **%90,0** |
| Median | Orta | Çok yüksek (tuz-biber) | %89,4 |
| Bilateral | Yüksek | Orta-Yüksek | **%90,0** |

### Tablo 2 — Eşikleme

| Yöntem | Işık değişimine dayanıklılık | Ayar gerekir mi? | Doğruluk |
|---|---|---|---|
| Sabit (Binary) | Düşük | Evet, elle | %90,0 |
| Otsu | Orta | Hayır | %85,0 |
| Adaptif | Yüksek | Blok boyutu ve C | **%92,8** |

### Tablo 3 — Morfoloji

| Yöntem | Etkisi | Doğruluk |
|---|---|---|
| Açma | Gürültü noktalarını siler | **%90,0** |
| Kapama | Delikleri doldurur | %88,9 |
| Açma + Kapama | İkisi birden | **%90,0** |

### Tablo 4 — Kontrast

| Yöntem | Kontrast artışı | Görsel doğallık | Doğruluk |
|---|---|---|---|
| Histogram eşitleme | Çok yüksek | Düşük | %88,3 |
| CLAHE | Dengeli | Yüksek | %88,3 |

### Tablo 5 — Klasik ile YOLO

| Yöntem | Doğruluk | Hız | Eğitim | Açıklanabilirlik |
|---|---|---|---|---|
| Klasik (kNN) | %90,0 | Çok hızlı | Gerekmez | Yüksek |
| YOLO11n-cls | %99,4 | Hızlı | Gerekir | Düşük |

---

## 11. Ders notu eşleşme tablosu

Raporun ekine konacak tablo.

| Projedeki adım | Fonksiyon | Ders notu |
|---|---|---|
| Kütüphaneler | `import cv2, numpy, matplotlib` | 3. Bölüm › 5. Konu › Hücre 4 |
| Görüntüyü ekrana basma | `display_img` | 3. Bölüm › 8. Konu (Assessment) › Hücre 6 |
| Fotoğraf okuma | `cv2.imread` | 2. Bölüm › 1. Konu › Hücre 4 |
| BGR → RGB | `cv2.cvtColor(..., COLOR_BGR2RGB)` | 2. Bölüm › 1. Konu › Hücre 10 |
| Kanallara erişim | `hsv[:,:,1]` | 1. Bölüm › 1. Konu › Hücre 14-16 |
| NumPy dilimleme (kırpma) | `img[y1:y2, x1:x2]` | 1. Bölüm › 1. Konu |
| HSV / HLS | `COLOR_BGR2HSV`, `COLOR_BGR2HLS` | 3. Bölüm › 1. Konu › Hücre 7, 8 |
| Görüntü birleştirme | `cv2.addWeighted` | 3. Bölüm › 2. Konu (Blending) › Hücre 7 |
| Sabit eşikleme | `cv2.threshold(..., THRESH_BINARY)` | 3. Bölüm › 3. Konu › Hücre 8 |
| Adaptif eşikleme | `cv2.adaptiveThreshold` | 3. Bölüm › 3. Konu › Hücre 19, 22 |
| Ortalama / Gaussian / Median / Bilateral | `cv2.blur`, `GaussianBlur`, `medianBlur`, `bilateralFilter` | 3. Bölüm › 4. Konu › Hücre 19, 23, 25, 31 |
| Aşındırma, açma, kapama | `cv2.erode`, `MORPH_OPEN`, `MORPH_CLOSE` | 3. Bölüm › 5. Konu › Hücre 6, 11, 12 |
| Sobel, Laplacian | `cv2.Sobel`, `cv2.Laplacian` | 3. Bölüm › 6. Konu › Hücre 6, 7, 8 |
| Morfolojik gradyan | `MORPH_GRADIENT` | 3. Bölüm › 6. Konu › Hücre 12 |
| Histogram | `cv2.calcHist` | 3. Bölüm › 7. Konu › Hücre 9, 15 |
| Maske | `cv2.bitwise_and` | 3. Bölüm › 7. Konu › Hücre 28 |
| Histogram eşitleme | `cv2.equalizeHist` | 3. Bölüm › 7. Konu › Hücre 37, 41 |
| CLAHE | `cv2.createCLAHE` | 3. Bölüm › 7. Konu › Hücre 46 |
| Dikdörtgen ve yazı | `cv2.rectangle`, `cv2.putText` | 2. Bölüm › 3. Konu › Hücre 6, 12 |
| Fare ile çizim | `cv2.setMouseCallback` | 2. Bölüm › Mouse_sürükleyerek_dikdörtgen › Hücre 1 |
| Kamera | `cv2.VideoCapture` | 4. Bölüm › 1. Konu › Hücre 3 |
| Video dosyası | `cv2.VideoCapture('video.mp4')` | 4. Bölüm › 2. Konu › Hücre 3 |
| Otsu eşikleme | `THRESH_OTSU` | ⚠️ Ders dışı ek |
| Histogram karşılaştırma, kNN | `cv2.compareHist` | ⚠️ Ders dışı ek |
| YOLO | `ultralytics` | ⚠️ Ders dışı (karşılaştırma için) |

**Kullanılan ders konusu sayısı:** 4 bölümün hepsinden, 3. Bölüm'ün 8 konusunun 7'sinden (1–7) kod kullanılıyor.

---

## 12. Yapılacaklar listesi

| # | İş | Durum |
|---|---|---|
| 1 | Veri setini indirip klasörlemek | ✅ Hazır (`Banknot_Projesi/gercek_veri`) |
| 2 | Klasik yöntem notebook'u (adım adım) | ✅ Hazır (`1_Klasik_Yontem_Gercek_TL.ipynb`) |
| 3 | YOLO notebook'u | ✅ Hazır (`2_YOLO_Yontemi_Gercek_TL.ipynb`) |
| 4 | Karşılaştırma raporu (PDF, ilk sürüm) | ✅ Hazır (`Banknot_Tanima_Karsilastirma_Raporu.pdf`) |
| 5 | **Kıyas deneyleri notebook'u (Deney 1–8)** | ⬜ Bu belgedeki kodlarla yapılacak |
| 6 | Her deney için yan yana görseller | ⬜ |
| 7 | Raporu kıyas bölümleriyle genişletmek | ⬜ |
| 8 | Kamera modu demo videosu | ⬜ |
| 9 | Sunum | ⬜ |
