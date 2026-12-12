"""
İP1 - Eğitim döngüsü ve model tarifleri.

`egit()` yazarların `train_model()` fonksiyonunun aynısıdır (aynı adımlar, aynı
sırada, aynı rastgelelik tüketimi); tek fark her epokta eğitim kaybı, doğrulama
kaybı ve doğrulama dengeli doğruluğunu kaydetmesidir (makaledeki kayıp eğrisi
grafikleri için).

Tarifler (kayıp, optimizer, öğrenme oranı planı) yazarların `run_cnn_bce` ve
`run_swin_frozen` fonksiyonlarından birebir alınmıştır. DINOv2 dalı, Swin
dalıyla aynı tarifi kullanır; böylece iki omurga arasındaki tek fark omurgadır.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ortak import (MODEL_INIT_SEED, NUM_EPOCHS, find_best_threshold, make_cnn,
                   make_swin_frozen, set_seed)
from dinov2_model import make_dinov2_frozen

PATIENCE = 15


def egit(model, train_loader, val_loader, criterion, optimizer, scheduler, device,
         num_epochs=NUM_EPOCHS, patience=PATIENCE):
    best_bal, best_t, best_state, best_epoch = 0, 0.5, None, 0
    patience_counter = 0
    gecmis = {"train_loss": [], "val_loss": [], "val_balacc": []}

    for epoch in range(num_epochs):
        model.train()
        toplam, n = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            toplam += loss.item() * images.size(0)
            n += images.size(0)

        model.eval()
        vp, vl, vloss, vn = [], [], 0.0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                logits = model(images)
                vloss += criterion(logits, labels.to(device)).item() * images.size(0)
                vn += images.size(0)
                vp.extend(torch.sigmoid(logits).cpu().numpy().flatten())
                vl.extend(labels.numpy().flatten())

        t, bal = find_best_threshold(np.array(vp), np.array(vl))
        gecmis["train_loss"].append(toplam / n)
        gecmis["val_loss"].append(vloss / vn)
        gecmis["val_balacc"].append(bal)

        if bal > best_bal:
            best_bal, best_t, best_epoch = bal, t, epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(bal)
            else:
                scheduler.step()

        if patience_counter >= patience:
            break

    model.load_state_dict(best_state)
    return model, {"balanced_accuracy": best_bal, "threshold": best_t,
                   "epoch": best_epoch, "history": gecmis}


def _isinma_kosinus(opt):
    warmup = 5

    def lr_lam(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        return 0.5 * (1 + np.cos(np.pi * (epoch - warmup) / (NUM_EPOCHS - warmup)))

    return optim.lr_scheduler.LambdaLR(opt, lr_lam)


def egit_cnn(train_g, val_g, device):
    """Yazarların run_cnn_bce tarifi."""
    set_seed(MODEL_INIT_SEED)
    model = make_cnn().to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    return egit(model, train_g, val_g, crit, opt, sched, device)


def _egit_dondurulmus_omurga(model, train_r, val_r, device):
    """Yazarların run_swin_frozen tarifi (pos_weight=3, AdamW 1e-3, ısınma + kosinüs)."""
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]).to(device))
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=1e-3, weight_decay=0.01)
    return egit(model, train_r, val_r, crit, opt, _isinma_kosinus(opt), device)


def egit_swin(train_r, val_r, device):
    set_seed(MODEL_INIT_SEED)
    model = make_swin_frozen().to(device)
    return _egit_dondurulmus_omurga(model, train_r, val_r, device)


def egit_dinov2(train_r, val_r, device):
    set_seed(MODEL_INIT_SEED)
    model = make_dinov2_frozen().to(device)
    return _egit_dondurulmus_omurga(model, train_r, val_r, device)
