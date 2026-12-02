import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
import matplotlib.pyplot as plt

# 1. Modeli ve Katmanları Hazırla
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model.eval()

features_blobs = []
def hook(module, input, output):
    features_blobs.append(output)

model.layer2.register_forward_hook(hook)
model.layer3.register_forward_hook(hook)

avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

# 2. Coreset Hafıza Bankasını Yükle
memory_bank_path = 'patchcore_results/patchcore_memory_bank.npy'
memory_bank = np.load(memory_bank_path)
print(f"Hafıza Bankası Yüklendi! Boyut: {memory_bank.shape} (1724 adet 384-boyutlu sağlam doku vektörü)")

# 3. Analiz Fonksiyonu
def analyze_sample(image_path, label_name):
    global features_blobs
    features_blobs.clear()
    
    # Görüntü Ön İşleme
    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor_img = (img_resized / 255.0 - mean) / std
    tensor_img = torch.tensor(tensor_img).permute(2, 0, 1).unsqueeze(0).float()
    
    # Modelden Geçir (Öznitelik Çıkarımı)
    with torch.no_grad():
        _ = model(tensor_img)
        
    f_layer2 = avg_pool(features_blobs[0]) # (1, 128, 28, 28)
    f_layer3 = avg_pool(features_blobs[1]) # (1, 256, 14, 14)
    
    # Layer 2'yi Layer 3'ün boyutuna (14x14) küçült
    f_layer2_resized = nn.functional.interpolate(f_layer2, size=(14, 14), mode='bilinear', align_corners=False)
    
    # Katmanları birleştir: 128 + 256 = 384 kanal, 14x14 ızgara
    combined = torch.cat([f_layer2_resized, f_layer3], dim=1) # (1, 384, 14, 14)
    patches = combined.squeeze(0).permute(1, 2, 0).reshape(-1, 384).numpy() # (196, 384)
    
    # Mesafeleri Hesapla (196 noktanın her biri için hafıza bankasına en yakın mesafe)
    # Formül: ||x - y||^2 = x^2 + y^2 - 2xy^T
    x2 = np.sum(patches**2, axis=1, keepdims=True)
    y2 = np.sum(memory_bank**2, axis=1, keepdims=True).T
    dist_matrix = np.sqrt(np.maximum(x2 + y2 - 2 * np.dot(patches, memory_bank.T), 0))
    patch_scores = np.min(dist_matrix, axis=1) # 196 adet puan
    
    # 14x14 Izgaraya Dönüştür
    patch_grid = patch_scores.reshape(14, 14)
    
    # Görsel Seviyesindeki Anomali Skoru = En kötü (en yüksek) yamanın puanı
    max_score = float(np.max(patch_scores))
    min_score = float(np.min(patch_scores))
    mean_score = float(np.mean(patch_scores))
    
    max_idx = np.unravel_index(np.argmax(patch_grid), patch_grid.shape) # (satır, sütun)
    
    THRESHOLD = 2.703
    decision = "SAGLAM (OK)" if max_score <= THRESHOLD else "KUSURLU (NOK)"
    
    print("\n" + "="*70)
    print(f"ANALİZ EDİLEN: {label_name} ({os.path.basename(image_path)})")
    print("="*70)
    print(f"14x14 Izgara Üzerindeki 196 Yamanın Puan Dağılımı:")
    print(f" -> En Düşük (En Sağlam) Nokta : {min_score:.3f}")
    print(f" -> Ortalama Nokta Puanı        : {mean_score:.3f}")
    print(f" -> EN KÖTÜ NOKTA (Max Skor)   : {max_score:.3f}  --> [Satır: {max_idx[0]}, Sütun: {max_idx[1]}]")
    print(f" -> Nihai Karar (Eşik {THRESHOLD}) : {decision}")
    
    # 14x14 mini matrisi konsola görsel olarak çiz
    print("\n14x14 Bölgesel Isı Puanları (2.70 üzeri hatalı bölgeler yıldızla işaretlidir):")
    for r in range(14):
        row_str = " ".join([f"{patch_grid[r, c]:.2f}*" if patch_grid[r, c] > THRESHOLD else f"{patch_grid[r, c]:.2f} " for c in range(14)])
        print(f"Satır {r:2d} | {row_str}")

    # Görselleştirme Grafiği Oluştur
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. Orijinal Görüntü
    axes[0].imshow(img_resized)
    axes[0].set_title(f"Orijinal Görsel: {label_name}", fontsize=12)
    axes[0].axis('off')
    
    # 2. 14x14 Yama Matrisi (Pikselleşmiş Patch Skoru)
    im1 = axes[1].imshow(patch_grid, cmap='jet', vmin=1.8, vmax=3.5)
    axes[1].plot(max_idx[1], max_idx[0], 'w*', markersize=15, label=f"Max Hata ({max_score:.2f})")
    axes[1].legend(loc="upper right")
    axes[1].set_title("14x14 Yama Bazlı Mesafe Izgarası", fontsize=12)
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
    # 3. Orijinal Üzerine Isı Haritası Bindirme
    heatmap_resized = cv2.resize(patch_grid, (224, 224), interpolation=cv2.INTER_CUBIC)
    heatmap_clipped = np.clip((heatmap_resized - 1.8) / (3.5 - 1.8), 0, 1)
    heatmap_color = cv2.applyColorMap((heatmap_clipped * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    overlay = cv2.addWeighted(img_resized, 0.6, heatmap_color, 0.4, 0)
    axes[2].imshow(overlay)
    
    color_box = 'green' if max_score <= THRESHOLD else 'red'
    axes[2].set_title(f"Isı Haritası Overlay -> {decision}\nSkor: {max_score:.3f} | Eşik: {THRESHOLD}", 
                      fontsize=12, fontweight='bold', color=color_box)
    axes[2].axis('off')
    
    out_file = f"patchcore_analiz_{label_name.lower().replace(' ', '_')}.png"
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"\nGörselleştirme kaydedildi: {out_file}")

# Test Edilecek 2 Örnek
analyze_sample('metal_nut_dataset/metal_nut/test/good/000.png', 'SAGLAM_SOMUN')
analyze_sample('metal_nut_dataset/metal_nut/test/bent/000.png', 'BUKUK_HATALI_SOMUN')
