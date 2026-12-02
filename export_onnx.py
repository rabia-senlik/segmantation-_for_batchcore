import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from pathlib import Path

OUTPUT_DIR = Path(r"C:\Users\rabia.senlik\Desktop\for_iamge_dataset_ML\patchcore_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
onnx_path = OUTPUT_DIR / "resnet18_extractor.onnx"

# Az önce kullandığımız aynı özellik çıkarıcı mimari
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
        
        # 14x14 olan layer3'ü 28x28'e büyüt ve layer2 ile birleştir
        f_layer3_up = F.interpolate(f_layer3, size=f_layer2.shape[-2:], mode="bilinear", align_corners=False)
        features = torch.cat([f_layer2, f_layer3_up], dim=1)
        features = F.avg_pool2d(features, kernel_size=3, stride=1, padding=1)
        return features

print("Model yükleniyor...")
model = PatchCoreFeatureExtractor().eval()

# Jetson Nano için örnek girdi: [Batch: 1, Kanallar: 3, Yükseklik: 224, Genişlik: 224]
dummy_input = torch.randn(1, 3, 224, 224)

print(f"ONNX formatına ihraç ediliyor: {onnx_path} ...")
torch.onnx.export(
    model,
    dummy_input,
    str(onnx_path),
    export_params=True,
    opset_version=11,  # Jetson Nano TensorRT ile %100 tam uyumlu opset
    do_constant_folding=True,
    input_names=["input"],
    output_names=["features"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "features": {0: "batch_size"}
    }
)

print(f"✓ Başarıyla tamamlandı! Dosya: {onnx_path}")
print(f"✓ Dosya boyutu: {onnx_path.stat().st_size / (1024*1024):.2f} MB")
