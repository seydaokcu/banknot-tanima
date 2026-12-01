"""YOLOv8 (best.pt) modelini klasik yöntemle aynı test kümesinde değerlendirir.

Çıktılar:
  rapor_gorselleri/30_*.png ...  (eğitim eğrileri, karışıklık matrisi, zor koşullar, kıyas)
  yolo_sonuclar.json
Çalıştırma (proje klasöründe):  py -3.12 5_YOLO_Test_Degerlendirme.py
"""
import os, json, time, glob
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

MODEL_YOLU = 'banknot_yolov8n/weights/best.pt'
VERI_KOK = os.path.abspath('veriseti')
RAPOR = 'rapor_gorselleri'
os.makedirs(RAPOR, exist_ok=True)

SINIFLAR = ['10', '100', '20', '200', '5', '50']
kupurler = ['5', '10', '20', '50', '100', '200']

# ---------------- model ve eğitim bilgisi ----------------
model = YOLO(MODEL_YOLU)
print('Model sınıfları:', model.names)
ck = torch.load(MODEL_YOLU, map_location='cpu', weights_only=False)
egitim = {k: ck.get(k) for k in ['epoch', 'date', 'version']}
args = ck.get('train_args', {}) or {}
egitim['args'] = {k: args.get(k) for k in ['model', 'epochs', 'imgsz', 'batch', 'patience', 'optimizer', 'lr0', 'seed']}
egitim['train_metrics'] = ck.get('train_metrics')
tr = ck.get('train_results')
print('Eğitim:', json.dumps(egitim, default=str, ensure_ascii=False, indent=1))

if tr:
    sut = {k.strip(): v for k, v in tr.items()}
    ep = sut['epoch']
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for k, ad in [('train/box_loss', 'eğitim box kaybı'), ('train/cls_loss', 'eğitim sınıf kaybı'),
                  ('val/box_loss', 'doğrulama box kaybı'), ('val/cls_loss', 'doğrulama sınıf kaybı')]:
        if k in sut:
            ax[0].plot(ep, sut[k], label=ad)
    ax[0].set_xlabel('epoch'); ax[0].legend(); ax[0].set_title('Kayıplar')
    for k, ad in [('metrics/mAP50(B)', 'mAP50'), ('metrics/mAP50-95(B)', 'mAP50-95'),
                  ('metrics/precision(B)', 'precision'), ('metrics/recall(B)', 'recall')]:
        if k in sut:
            ax[1].plot(ep, sut[k], label=ad)
    ax[1].set_xlabel('epoch'); ax[1].legend(); ax[1].set_title('Doğrulama başarısı')
    plt.tight_layout(); plt.savefig(RAPOR + '/30_yolo_egitim_egrileri.png', dpi=150); plt.close()
    egitim['egitim_egrisi'] = {k: [float(x) for x in v] for k, v in sut.items()}

# ---------------- mAP (test) ----------------
yaml_yol = os.path.join(VERI_KOK, 'data_yerel.yaml')
with open(yaml_yol, 'w', encoding='utf-8') as f:
    f.write(f"path: {VERI_KOK}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 6\nnames: {SINIFLAR}\n")
metr = model.val(data=yaml_yol, split='test', imgsz=640, batch=8, device='cpu', plots=False, verbose=False)
map50, map5095 = float(metr.box.map50), float(metr.box.map)
print('Test mAP50 %.4f  mAP50-95 %.4f' % (map50, map5095))

# ---------------- test fotoğrafları ----------------
test_img, test_etiket, test_dosya = [], [], []
for yol in sorted(glob.glob(VERI_KOK + '/test/images/*')):
    dosya = os.path.basename(yol)
    lbl = VERI_KOK + '/test/labels/' + os.path.splitext(dosya)[0] + '.txt'
    if not os.path.exists(lbl):
        continue
    s = open(lbl).read().split()
    if not s:
        continue
    test_img.append(cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR))
    test_etiket.append(SINIFLAR[int(s[0])])
    test_dosya.append(dosya)
print(len(test_img), 'test fotoğrafı')

def tahmin_et(resimler):
    t = []
    for img in resimler:
        r = model(img, conf=0.25, verbose=False, device='cpu')[0]
        if len(r.boxes) == 0:
            t.append('yok')
        else:
            t.append(model.names[int(r.boxes.cls[int(r.boxes.conf.argmax())])])
    return t

def yuzde(t):
    return round(100 * sum(a == b for a, b in zip(t, test_etiket)) / len(test_etiket), 1)

model(test_img[0], verbose=False, device='cpu')   # ısınma
t0 = time.time()
tahmin = tahmin_et(test_img)
sure_ms = 1000 * (time.time() - t0) / len(test_img)
print('YOLO doğruluk %', yuzde(tahmin), ' kutu yok:', tahmin.count('yok'), ' süre %.1f ms (CPU)' % sure_ms)

kupur_basari = {}
for k in kupurler:
    idx = [i for i in range(len(test_etiket)) if test_etiket[i] == k]
    kupur_basari[k] = f'{sum(tahmin[i] == k for i in idx)}/{len(idx)}'
print('Kupür bazında:', kupur_basari)

etiketler = kupurler + (['yok'] if 'yok' in tahmin else [])
matris = np.zeros((6, len(etiketler)), dtype=int)
for i in range(len(test_etiket)):
    matris[kupurler.index(test_etiket[i]), etiketler.index(tahmin[i])] += 1
plt.figure(figsize=(6, 5))
plt.imshow(matris, cmap='Blues')
for r in range(matris.shape[0]):
    for c in range(matris.shape[1]):
        plt.text(c, r, matris[r, c], ha='center', va='center')
plt.xticks(range(len(etiketler)), etiketler); plt.yticks(range(6), kupurler)
plt.xlabel('Tahmin'); plt.ylabel('Gerçek'); plt.title('YOLOv8n — test')
plt.savefig(RAPOR + '/31_yolo_karisiklik.png', dpi=150, bbox_inches='tight'); plt.close()

hatalar = [(test_dosya[i], test_etiket[i], tahmin[i]) for i in range(len(tahmin)) if tahmin[i] != test_etiket[i]]
if hatalar:
    plt.figure(figsize=(16, 4 * ((min(8, len(hatalar)) + 3) // 4)))
    for n, i in enumerate([i for i in range(len(tahmin)) if tahmin[i] != test_etiket[i]][:8]):
        plt.subplot((min(8, len(hatalar)) + 3) // 4, 4, n + 1)
        plt.imshow(cv2.cvtColor(cv2.resize(test_img[i], (224, 224)), cv2.COLOR_BGR2RGB))
        plt.title(f'gerçek {test_etiket[i]} / tahmin {tahmin[i]}'); plt.axis('off')
    plt.tight_layout(); plt.savefig(RAPOR + '/32_yolo_hatali_ornekler.png', dpi=150); plt.close()

# ---------------- zor koşullar (klasik notebook ile birebir aynı) ----------------
def karart(img): return cv2.convertScaleAbs(img, alpha=0.5, beta=0)
def parlat(img): return cv2.convertScaleAbs(img, alpha=1.0, beta=80)
def bulaniklastir(img): return cv2.GaussianBlur(img, (9, 9), 0)
def gurultu(img):
    np.random.seed(0)
    return np.clip(img + np.random.normal(0, 20, img.shape), 0, 255).astype(np.uint8)
def dondur(img): return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
kosullar = {'normal': None, 'karanlik': karart, 'parlak': parlat,
            'bulanik': bulaniklastir, 'gurultulu': gurultu, 'donmus': dondur}
d8 = {}
for ad, f in kosullar.items():
    d8[ad] = yuzde(tahmin_et(test_img if f is None else [f(r) for r in test_img]))
    print(ad, d8[ad])

# ---------------- kasa (klasik notebook ile aynı 8 fotoğraf) ----------------
np.random.seed(42)
kasa = np.random.choice(len(test_img), 8, replace=False)
kasa_yolo = sum(int(tahmin[i]) for i in kasa if tahmin[i] != 'yok')
kasa_gercek = sum(int(test_etiket[i]) for i in kasa)
print('Kasa: gerçek', kasa_gercek, 'YOLO', kasa_yolo)

# ---------------- klasik ile kıyas grafiği ----------------
klasik = json.load(open('klasik_sonuclar.json', encoding='utf-8'))
x = np.arange(len(kosullar))
plt.figure(figsize=(10, 5))
plt.bar(x - 0.2, [klasik['zor_kosullar_test'][a]['en iyi'] for a in kosullar], 0.4, label='Klasik (en iyi)', color='#9e9e9e')
plt.bar(x + 0.2, [d8[a] for a in kosullar], 0.4, label='YOLOv8n', color='#1f77b4')
plt.xticks(x, list(kosullar.keys())); plt.ylabel('Doğruluk (%) - test'); plt.ylim(0, 100)
plt.legend(); plt.title('Zor koşullarda doğruluk: klasik ve YOLOv8n')
plt.savefig(RAPOR + '/33_klasik_yolo_kosullar.png', dpi=150, bbox_inches='tight'); plt.close()

json.dump({'egitim': egitim, 'test_map50': map50, 'test_map50_95': map5095,
           'dogruluk': yuzde(tahmin), 'kutu_yok': tahmin.count('yok'), 'sure_ms_cpu': round(sure_ms, 1),
           'kupur_basari': kupur_basari, 'karisiklik': matris.tolist(), 'hatalar': hatalar,
           'zor_kosullar': d8, 'kasa': {'gercek': kasa_gercek, 'yolo': kasa_yolo}},
          open('yolo_sonuclar.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
print('Kaydedildi: yolo_sonuclar.json')
