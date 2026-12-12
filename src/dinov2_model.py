"""
İP2 - Önerilen omurga: dondurulmuş DINOv2 ViT-S/14 + doğrusal sınıflandırıcı.

Swin-T dalının (yazarların `make_swin_frozen`) birebir karşılığıdır:
omurga dondurulur, üstüne Dropout(0.5) + Linear(özellik, 1) eklenir ve
yalnızca bu katman eğitilir. Böylece A ile C arasındaki tek fark omurga olur.

DINOv2 ağırlıkları timm üzerinden (Hugging Face: timm/vit_small_patch14_dinov2.lvd142m)
ilk çalıştırmada indirilir. Giriş 224x224 (14 piksellik yamalarla 16x16 belirteç);
konum gömmeleri timm tarafından 224 çözünürlüğe yeniden örneklenir.
Normalizasyon: ImageNet ortalama/std (yazarların RGB yükleyicisiyle aynı).
"""

import timm
import torch
import torch.nn as nn

DINOV2_ADI = "vit_small_patch14_dinov2.lvd142m"


class DondurulmusDINOv2(nn.Module):
    def __init__(self, dropout=0.5, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            DINOV2_ADI, pretrained=pretrained, num_classes=0, img_size=224
        )
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.num_features, 1))

    def train(self, mode=True):
        # Omurga her zaman değerlendirme kipinde kalır (dondurulmuş)
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        return self.head(self.backbone(x))


def make_dinov2_frozen(pretrained=True):
    return DondurulmusDINOv2(pretrained=pretrained)


def dinov2_reshape_transform(tensor, h=16, w=16):
    """Grad-CAM için: ViT belirteçlerini (B, 1+N, C) -> (B, C, H, W) haritasına çevirir.

    timm DINOv2'de ilk belirteç sınıf (CLS) belirtecidir; kayıt belirteci yoktur.
    """
    sonuc = tensor[:, 1:, :].reshape(tensor.size(0), h, w, tensor.size(2))
    return sonuc.permute(0, 3, 1, 2)
