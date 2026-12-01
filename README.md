# Türk Banknotu Kupür Tanıma: Klasik Görüntü İşleme ve YOLOv8

Bartın Üniversitesi, *Görüntü İşlemenin Temelleri* dersi projesi.
Türk lirası banknotlarının kupürünü (5, 10, 20, 50, 100, 200 TL) iki yöntemle tanır ve karşılaştırır:

1. **Klasik görüntü işleme** (makine öğrenmesi yok): HSV dönüşümü, eşikleme ile maske, morfolojik açma, ton/renk histogramı ve kurala dayalı karar.
   - **Yöntem A:** Ton aralığı kuralı. Maskedeki pikseller kupürlere oy verir.
   - **Yöntem B:** Her kupür için referans H×S histogramı ve `cv2.compareHist` (Bhattacharyya) ile karşılaştırma.
2. **YOLOv8n:** Colab'da eğitilmiş nesne algılama modeli.

## Sonuçlar (test kümesi, 359 fotoğraf)

| Koşul | Klasik A | Klasik B | YOLOv8n |
|---|---|---|---|
| Normal | %60,2 | %78,0 | %99,7 |
| Karanlık | %57,9 | %65,2 | %100 |
| Parlak | %57,4 | %42,6 | %96,9 |
| Bulanık | %59,9 | %78,0 | %99,7 |
| Gürültülü | %60,7 | %76,0 | %94,7 |
| Dönmüş | %59,9 | %76,9 | %98,3 |

YOLOv8n test mAP50: 0,997, mAP50-95: 0,874.
Hız (CPU): Yöntem A 0,8 ms/fotoğraf, YOLOv8n 35,9 ms/fotoğraf.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `Banknot_Tanima_Karsilastirma_Plani.md` | Proje planı |
| `3_YOLOv8_Egitim_Colab.ipynb` | YOLOv8n eğitimi (Google Colab, Drive) |
| `4_Klasik_Yontem_Deneyler.ipynb` | Klasik yöntem ve deneyler (çıktılarıyla) |
| `5_YOLO_Test_Degerlendirme.py` | `best.pt` modelinin test kümesinde değerlendirilmesi |
| `banknot_yolov8n/` | Colab eğitim çıktıları ve ağırlıklar (`weights/best.pt`) |
| `rapor_gorselleri/` | Rapordaki şekiller |
| `rapor_tablolari.md`, `klasik_sonuclar.json`, `yolo_sonuclar.json` | Sayısal sonuçlar |
| `Banknot_Tanima_Raporu_duzeltilmis.docx` | Proje raporu |

## Veri seti

Roboflow Universe, *Bankot para tanıma2* v1 (CC BY 4.0):
https://universe.roboflow.com/bankot-para-tanma/bankot-para-tanima2/dataset/1

YOLOv8 formatında indirip proje klasörüne `veriseti/` adıyla açın (`train/`, `valid/`, `test/`).

## Çalıştırma

```bash
pip install opencv-python numpy matplotlib ultralytics jupyter
jupyter notebook 4_Klasik_Yontem_Deneyler.ipynb
python 5_YOLO_Test_Degerlendirme.py
```
