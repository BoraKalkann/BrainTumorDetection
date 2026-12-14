"""Sızıntı deneyi için ince ayarsız (ImageNet) ResNet-50 öznitelikleri. Fold'dan bağımsız, tek seferlik.
Çalıştırma (projects/braintumor içinden):
    python -m src.frozen_features
Çıktı: features/resnet50_imagenet.npz (3064 x 2048)
"""
import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(KOK, "temiz_veri")
ORT = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
SS = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def main():
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(os.path.join(VERI, "meta.csv"))
    model = models.resnet50(weights="IMAGENET1K_V2")
    model.fc = nn.Identity()
    model = model.to(cihaz).eval()
    print(f"cihaz: {torch.cuda.get_device_name(0) if cihaz == 'cuda' else 'CPU'} | {len(df)} kesit")

    oznitelik = []
    dosyalar = list(df["dosya"])
    with torch.no_grad():
        for i in range(0, len(dosyalar), 32):
            parti = []
            for d in dosyalar[i:i + 32]:  # CNN notebook'uyla aynı girdi: 224², gri → 3 kanal, ImageNet normalizasyonu
                img = cv2.resize(cv2.imread(os.path.join(VERI, "goruntuler", d), 0), (224, 224), interpolation=cv2.INTER_AREA)
                parti.append((np.repeat(img[None].astype(np.float32) / 255, 3, axis=0) - ORT) / SS)
            oznitelik.append(model(torch.from_numpy(np.stack(parti)).to(cihaz)).cpu().numpy())
            if (i // 32) % 20 == 0:
                print(f"{i + len(parti)}/{len(dosyalar)}")

    X = np.concatenate(oznitelik).astype(np.float32)
    cikis = os.path.join(KOK, "features", "resnet50_imagenet.npz")
    np.savez_compressed(cikis, no=df["no"].values, X=X)
    print(f"{cikis} | {X.shape}")


if __name__ == "__main__":
    main()
