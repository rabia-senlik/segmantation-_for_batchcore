# segmantation-_for_batchcore

Endüstriyel kalite kontrol hatları için **PatchCore** tabanlı, denetimsiz (unsupervised / one-class) **anomali tespiti ve piksel/yama seviyesi hata segmentasyonu** projesi.

Bu sistem, üretim hattından yalnızca **sağlam (OK)** ürün görüntülerini öğrenerek bir **Hafıza Bankası (Memory Bank)** oluşturur; canlı test sırasında gelen parçalar üzerindeki kırık, eğilme (`bent`), çizik (`scratch`), ters duruş (`flip`) ve yüzey renk bozulması (`color`) gibi kusurları Öklid mesafesi üzerinden tespit edip operatör ekranına sabit skalalı ısı haritası olarak yansıtır.

---

## Saha Senaryosu ve Problem Tanımı

Gerçek üretim hatlarında binlerce farklı hata tipini etiketlemek maliyetli ve çoğu zaman imkansızdır; çünkü hat üzerinde daha önce hiç görülmemiş yeni bir kusur her an ortaya çıkabilir. Bu nedenle geleneksel sınıflandırma (classification) yerine **tek sınıflı anomali tespiti (PatchCore)** tercih edilmiştir:

1. **Eğitimde hata örneği gerekmez:** Yalnızca `220` adet sağlam somun görüntüsü (`train/good`) üzerinden sağlam yüzey ve geometri sözlüğü çıkarılır.
2. **Sabit referanslı görselleştirme:** Acemi anomali sistemlerinde sıkça yapılan *resim başına min-max normalizasyon* hatası (sağlam parçada bile doğal gürültüyü kıpkırmızı gösterme sorunu) yerine **Global Sabit Skala (`MIN_VAL = 1.8`, `MAX_VAL = 3.6`)** kullanılarak operatörün yalnızca gerçek kusurları kırmızı görmesi sağlanmıştır.
3. **Edge / Saha Dağıtımına Hazır Omurga:** Öznitelik çıkarıcı model, NVIDIA GPU üzerinde eğitilip/doğrulanıp **ONNX (Opset 11)** formatında **NVIDIA Jetson / TensorRT** hatlarına aktarılabilecek şekilde modüler tasarlanmıştır.

---

## Mimari ve Çalışma Mantığı

```text
[Girdi Görseli 224x224]
        │
        ▼
┌───────────────────────────────────────────┐
│  ResNet-18 Backbone (ImageNet Pretrained) │
│   ├─ layer2 (28x28 x 128) -> İnce Doku    │
│   └─ layer3 (14x14 x 256) -> Makro Yapı   │
└───────────────────────────────────────────┘
        │  Bilinear Upsample (14x14 -> 28x28)
        │  Channel Concat (128 + 256 = 384)
        │  AvgPool2d (3x3, stride=1, padding=1)
        ▼
[784 Adet 384-Boyutlu Yama Vektörü]
        │
        ├──► Eğitim (train/good - 220 görsel):
        │    172.480 vektör -> Coreset (%1) -> 1.724 vektörlük Memory Bank
        │
        └──► Test / Canlı Hat:
             torch.cdist(test_patches, memory_bank)
             ├─ Nokta Mesafesi -> 28x28 Anomali Haritası -> Global Isı Haritası
             └─ En Yüksek 10 Nokta Ortalaması -> Image-Level Anomali Skoru
```

### Temel Bileşenler
- **Çok Katmanlı Öznitelik Çıkarımı (`PatchCoreFeatureExtractor`):** Sınıflandırma kafası (`layer4` ve `fc`) atılarak hem mikro yüzey dokularını koruyan `layer2` hem de genel parça geometrisini yakalayan `layer3` birleştirilir. `3x3` ortalama havuzlama (`F.avg_pool2d`) ile her yamanın komşu dokularla bağlamı harmanlanır.
- **Memory Bank & Coreset Örnekleme:** Sağlam somunlardan elde edilen `172.480` adet `384`-boyutlu yama vektörü `CORESET_SAMPLING_RATIO = 0.01` (%1) oranında örneklenerek `1.724` temsilci vektöre indirgenir. Bu sayede çıkarım maliyeti ciddi oranda düşürülür.
- **Global Isı Haritası (`MIN_VAL = 1.8`, `MAX_VAL = 3.6`):**
  - `≤ 1.8`: Sağlam metal yüzey taban mesafesi (ısı haritasında koyu mavi / şeffaf kalır).
  - `≥ 3.6`: Belirgin kusur tavan mesafesi (ısı haritasında tam kırmızı alarm üretir).
  - Parça kararı `OK` ise operatör görünümünde ısı haritası `%15` opaklıkla bastırılır; `NOK` ise `%40` opaklıkla kusur bölgesi vurgulanır.

---

## Kullanılan Donanım ve Ortam

| Bileşen | Spesifikasyon / Hedef | Kullanım Amacı |
| :--- | :--- | :--- |
| **Ana GPU Donanımı** | **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** | Geliştirme, bellek bankası oluşturma, öznitelik çıkarımı ve test doğrulama |
| **Edge / Saha Hedefi** | **NVIDIA Jetson Nano / TensorRT (ONNX Opset 11)** | `export_onnx.py` üzerinden sahada düşük gecikmeli (real-time) çıkarım |
| **Yazılım Yığını** | Python, PyTorch, Torchvision, OpenCV, NumPy, scikit-learn | Model çıkarımı, mesafe hesaplama, ROC-AUC / F1 metrikleri ve görselleştirme |

> **Not:** `run_patchcore_metal_nut.py` betiği CUDA mevcut olduğunda otomatik olarak NVIDIA GPU'yu (`cuda`), CUDA destekli PyTorch kurulu olmayan ortamlarda ise CPU'yu (`cpu`) kullanacak şekilde yapılandırılmıştır.

---

## Test Sonuçları (MVTec AD `metal_nut`)

**Veri Dağılımı:**
- **Eğitim (Sağlam):** `220` adet (`train/good`)
- **Test (Toplam 115 adet):** `good` (22), `bent` (25), `scratch` (23), `flip` (23), `color` (22)

**Ölçülen Metrikler (`CORESET_SAMPLING_RATIO = 0.01`, Top-10 Ortalama):**

| Metrik | Değer |
| :--- | :---: |
| **Image-Level ROC-AUC** | **%95.50** |
| **En İyi F1-Skor** | **%95.56** |
| **Optimum Eşik (Threshold)** | **2.703** |

### Örnek Çıktı Görselleri (`patchcore_results/`)

| Sağlam (`good`) | Eğilme (`bent`) | Çizik (`scratch`) | Ters Duruş (`flip`) | Renk Hatası (`color`) |
| :---: | :---: | :---: | :---: | :---: |
| ![good](patchcore_results/good_00_fixed.png) | ![bent](patchcore_results/bent_00_fixed.png) | ![scratch](patchcore_results/scratch_00_fixed.png) | ![flip](patchcore_results/flip_00_fixed.png) | ![color](patchcore_results/color_00_fixed.png) |

---

## Depo Yapısı

```text
.
├── run_patchcore_metal_nut.py        # Eğitim (Memory Bank), test, metrikler ve global ısı haritası üretimi
├── inspect_patchcore_step_by_step.py # Tekil örnek üzerinde 14x14 yama matrisi ve adım adım mesafe analizi
├── export_onnx.py                    # ResNet-18 öznitelik çıkarıcıyı Jetson/TensorRT uyumlu ONNX'e aktarma
├── patchcore_results/                # Üretilen sabit skalalı ısı haritası çıktıları (*_fixed.png)
└── .gitignore                        # Ham veri seti ve büyük ikili çıktı filtreleri
```

---

## Kurulum ve Çalıştırma

### 1. Gereksinimler
```bash
pip install torch torchvision opencv-python pillow numpy scikit-learn matplotlib
```
*(NVIDIA GPU hızlandırması için CUDA destekli PyTorch sürümünün kurulu olduğundan emin olun.)*

### 2. Eğitim, Test ve Isı Haritası Üretimi
MVTec AD `metal_nut` veri setini `metal_nut_dataset/metal_nut/` dizinine yerleştirdikten sonra:
```bash
python run_patchcore_metal_nut.py
```
Bu komut `patchcore_results/patchcore_memory_bank.pt` dosyasını ve örnek `*_fixed.png` ısı haritalarını üretir.

### 3. ONNX Dışa Aktarımı (Edge / TensorRT)
```bash
python export_onnx.py
```
Çıktı olarak `patchcore_results/resnet18_extractor.onnx` (Opset 11, dinamik batch eksenli) dosyasını oluşturur.

---

## Sahada Karşılaşılan Bulgular ve Geliştirilebilecek Yönler

Gerçek üretim hattı koşulları (konveyör titreşimi, aydınlatma değişimi, farklı hammadde partileri ve sıfır hata kaçırma zorunluluğu) göz önüne alındığında projenin bir sonraki fazı için geliştirme yol haritası:

1. **Rastgele Coreset Yerine Greedy K-Center / Farthest Point Sampling (FPS):**
   - Mevcut implementasyonda `np.random.choice` ile `%1` rastgele alt örnekleme yapılmaktadır. Rastgele seçim, nadir görülen ama yasal olan köşe/diş açılarını kaçırabilir.
   - Uzayın geometrik sınırlarını garanti altına alan *Greedy Coreset Subsampling* ile aynı hafıza boyutunda çok daha kararlı sağlam taban mesafesi elde edilebilir.
2. **F1-Skor Yerine %100 Recall (Zero Defect Leakage) Eşik Kalibrasyonu:**
   - Mevcut kod F1-skoru maksimize eden eşiği (`2.703`) seçmektedir. Üretim hattında müşteriye hatalı parça gitmesini sıfırlamak için eşik değeri `Recall = 1.0` sağlayacak şekilde (`min(defect_scores) - margin`) aşağı çekilmelidir.
3. **Kusur Tipine Göre Top-K ve Çözünürlük Optimizasyonu:**
   - Küçük/kılcal çiziklerde `[-10:].mean()` sağlam pikseller tarafından sulandırılabildiği için `[-3:].mean()` ve daha yüksek girdi çözünürlüğü (`288x288` veya `320x320`) kullanılmalıdır.
   - Kırık veya parça kopması gibi büyük yapısal hatalarda kırık yüzeyi hâlâ metal dokusu taşıdığından `layer3` ağırlığının artırılması veya `layer4` bağlamının eklenmesi başarıyı artırır.
4. **FAISS / TensorRT ile Hat Hızında Çıkarım:**
   - Coreset oranı `%5–%10` bandına çıkarıldığında `torch.cdist` yerine GPU üzerinde **FAISS** en yakın komşu araması ve **TensorRT FP16** motoru kullanılarak milisaniye mertebesinde çevrim süresi (cycle time) yakalanabilir.
5. **Konfigürasyon ve Aktif Öğrenme (Active Learning) Döngüsü:**
   - Sabit dosya yollarının (`Path(r"...")`) CLI argümanlarına veya YAML konfigürasyonuna taşınması, ayrıca `inspect_patchcore_step_by_step.py` ile ana eğitim boru hattının aynı `28x28` yama boyutunu ve `.pt`/`.npy` formatını paylaşacak şekilde birleştirilmesi önerilir.
   - Hat operatörlerinin "yanlış alarm (false positive)" olarak işaretlediği sağlam parçaların vardiya sonunda hafıza bankasına eklenmesiyle sistem yeni hammadde partilerine ve ortam ışığı değişimlerine otomatik uyum sağlayabilir.
