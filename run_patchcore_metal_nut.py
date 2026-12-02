import os
import time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

# 1. Konfigürasyon
DATA_DIR = Path(r"C:\Users\rabia.senlik\Desktop\for_iamge_dataset_ML\metal_nut_dataset\metal_nut")
OUTPUT_DIR = Path(r"C:\Users\rabia.senlik\Desktop\for_iamge_dataset_ML\patchcore_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
CORESET_SAMPLING_RATIO = 0.01

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# 2. Veri Dönüşümleri
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. PatchCore Öznitelik Çıkarıcı Model (ResNet-18)
class PatchCoreFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.eval()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        f_layer2 = self.layer2(x)
        f_layer3 = self.layer3(f_layer2)
        
        f_layer3_up = F.interpolate(f_layer3, size=f_layer2.shape[-2:], mode="bilinear", align_corners=False)
        features = torch.cat([f_layer2, f_layer3_up], dim=1)
        features = F.avg_pool2d(features, kernel_size=3, stride=1, padding=1)
        return features

model = PatchCoreFeatureExtractor().to(device)

# 4. EĞİTİM (Sağlam Somunlardan Hafıza Bankası Oluşturma)
print("\n[AŞAMA 1] Sağlam Somunlar (train/good) İşleniyor...")
train_files = sorted(list((DATA_DIR / "train" / "good").glob("*.png")))

all_patch_embeddings = []
start_train = time.time()

with torch.no_grad():
    for idx, f in enumerate(train_files):
        img = Image.open(f).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)
        feat = model(tensor)
        feat = feat.squeeze(0).permute(1, 2, 0).reshape(-1, feat.shape[1])
        all_patch_embeddings.append(feat.cpu().numpy())

all_patch_embeddings = np.concatenate(all_patch_embeddings, axis=0)

# 5. Coreset Örnekleme
n_select = max(500, int(all_patch_embeddings.shape[0] * CORESET_SAMPLING_RATIO))
np.random.seed(42)
indices = np.random.choice(all_patch_embeddings.shape[0], size=n_select, replace=False)
memory_bank = all_patch_embeddings[indices]
memory_bank_tensor = torch.from_numpy(memory_bank).float().to(device)

bank_path = OUTPUT_DIR / "patchcore_memory_bank.pt"
torch.save(memory_bank_tensor, bank_path)
print(f"✓ Hafıza Bankası Hazırlandı: {bank_path}")

# 6. TEST VE SKOR HESAPLAMA
print("\n[AŞAMA 2] Test Verileri Skorlanıyor...")
test_classes = ["good", "bent", "scratch", "flip", "color"]

test_data_cache = []
y_true = []
y_scores = []

for cls_name in test_classes:
    cls_folder = DATA_DIR / "test" / cls_name
    files = sorted(list(cls_folder.glob("*.png")))
    is_anomaly = 0 if cls_name == "good" else 1
    
    for i, file_path in enumerate(files):
        orig_img = cv2.imread(str(file_path))
        pil_img = Image.open(file_path).convert("RGB")
        tensor = transform(pil_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            feat = model(tensor)
            h_f, w_f = feat.shape[-2:]
            feat_flat = feat.squeeze(0).permute(1, 2, 0).reshape(-1, feat.shape[1])
            
            dists = torch.cdist(feat_flat, memory_bank_tensor)
            min_dists, _ = torch.min(dists, dim=1)
            
            anomaly_map = min_dists.reshape(h_f, w_f).cpu().numpy()
            anomaly_score = float(np.sort(min_dists.cpu().numpy())[-10:].mean())
            
        y_true.append(is_anomaly)
        y_scores.append(anomaly_score)
        test_data_cache.append((cls_name, i, file_path, orig_img, anomaly_map, anomaly_score, is_anomaly))

y_true = np.array(y_true)
y_scores = np.array(y_scores)
auroc = roc_auc_score(y_true, y_scores)

precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[min(best_idx, len(thresholds)-1)]

print("\n" + "="*50)
print(f"Image-Level ROC-AUC: %{auroc * 100:.2f}")
print(f"En İyi F1-Skor     : %{f1_scores[best_idx] * 100:.2f}")
print(f"Optimum Eşik       : {best_threshold:.3f}")
print("="*50)

# 7. SABİT GLOBAL SKALA İLE GERÇEK ENDÜSTRİYEL ISI HARİTALARI ÜRETİMİ
print("\n[AŞAMA 3] Düzeltilmiş Endüstriyel Isı Haritaları Kaydediliyor...")

# Sabit referans aralığı (Global Scale - Resim başına normalize ETMEZ!)
MIN_VAL = 1.8   # Sağlam zemin mesafesi
MAX_VAL = 3.6   # Belirgin kusur mesafesi

for cls_name, i, file_path, orig_img, anomaly_map, anomaly_score, is_anomaly in test_data_cache:
    if i < 3:  # Her sınıftan ilk 3 örneği kaydet
        orig_h, orig_w = orig_img.shape[:2]
        
        # 1. Anomali haritasını orijinal boyuta büyüt ve yumuşat
        heat_resized = cv2.resize(anomaly_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        heat_blurred = cv2.GaussianBlur(heat_resized, (21, 21), 0)
        
        # 2. GLOBAL EŞİKLEME (Her resme göre değil, küresel ölçeğe göre normalize ediyoruz!)
        heat_clipped = np.clip((heat_blurred - MIN_VAL) / (MAX_VAL - MIN_VAL), 0.0, 1.0)
        heat_norm = (heat_clipped * 255).astype(np.uint8)
        
        # JET Renk Haritası (Mavi=Sağlam, Sarı=Şüpheli, Kırmızı=Hata)
        heatmap_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
        
        # 3. ENDÜSTRİYEL OPERATÖR GÖRÜNÜMÜ:
        # Eğer parça SAĞLAM ise (Skor < Threshold), ekrana kırmızı alarm basma!
        if anomaly_score <= best_threshold:
            # Sağlam parçada ısı haritasını çok hafif şeffaf yap, parça temiz görünsün:
            overlay = cv2.addWeighted(orig_img, 0.85, heatmap_color, 0.15, 0)
            status_text = f"GOOD | Skor: {anomaly_score:.2f} (OK)"
            text_color = (0, 255, 0) # Yeşil
        else:
            # Hatalı parçada hata bölgesi parlasın:
            overlay = cv2.addWeighted(orig_img, 0.60, heatmap_color, 0.40, 0)
            status_text = f"{cls_name.upper()} | Skor: {anomaly_score:.2f} (NOK)"
            text_color = (0, 0, 255) # Kırmızı
            
        cv2.putText(overlay, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2)
        
        out_name = f"{cls_name}_{i:02d}_fixed.png"
        cv2.imwrite(str(OUTPUT_DIR / out_name), overlay)

print(f"✓ Tüm düzeltilmiş görseller kaydedildi: {OUTPUT_DIR}")
