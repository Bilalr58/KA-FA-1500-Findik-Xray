"""
İP2 - Test zamanı çoğaltma (TTA).

Fındığın görüntüdeki yönü rastgele olduğu için yatay ve dikey çevirme sınıfı
değiştirmez. Her test görüntüsü için orijinal, yatay çevrilmiş ve dikey
çevrilmiş kopyaların sigmoid olasılıklarının ortalaması alınır.
Eğitimde de aynı iki çevirme kullanıldığından model bu dönüşümleri görmüştür.
"""

import numpy as np
import torch

# Görüntü tensörü (B, C, H, W): dims=[3] yatay, dims=[2] dikey çevirme
DONUSUMLER = {
    "orijinal": lambda x: x,
    "yatay": lambda x: torch.flip(x, dims=[3]),
    "dikey": lambda x: torch.flip(x, dims=[2]),
}


@torch.no_grad()
def olasiliklar(model, loader, device, tta=False, donusumler=("orijinal", "yatay", "dikey")):
    """Yükleyicideki tüm görüntüler için kusur olasılığı (y=1) ve etiketler."""
    model.eval()
    probs, labels = [], []
    for images, y in loader:
        images = images.to(device)
        if tta:
            p = torch.stack([torch.sigmoid(model(DONUSUMLER[d](images)))
                             for d in donusumler]).mean(0)
        else:
            p = torch.sigmoid(model(images))
        probs.extend(p.cpu().numpy().flatten())
        labels.extend(y.numpy().flatten())
    return np.array(probs), np.array(labels)


def tek_goruntu(model, x, tta=True):
    """Tek görüntü (1, C, H, W) için olasılık; prototipte kullanılır."""
    model.eval()
    with torch.no_grad():
        if tta:
            return float(torch.stack([torch.sigmoid(model(f(x))) for f in DONUSUMLER.values()]).mean())
        return float(torch.sigmoid(model(x)))
