"""Métricas y predicciones sobre test."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config
from .model import criterio
from .preprocessing import mayor_region, normalizar_zscore
from .utils import cargar, obtener_device


@torch.no_grad()
def evaluar(model, dl, device=None, umbral=config.UMBRAL):
    """Pérdida media y Dice global sobre un DataLoader."""
    device = device or obtener_device()
    model.eval(); perdida = inter = suma = 0.0; n = 0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        perdida += criterio(logits, y).item() * len(x); n += len(x)
        pred = (torch.sigmoid(logits) > umbral).float()
        inter += (pred * y).sum().item(); suma += (pred.sum() + y.sum()).item()
    return perdida / n, (2 * inter + 1e-6) / (suma + 1e-6)


@torch.no_grad()
def predecir(model, dl, device=None, umbral=config.UMBRAL):
    """Máscaras binarias predichas para todos los cortes del DataLoader."""
    device = device or obtener_device()
    model.eval(); preds = []
    for x, _ in dl:
        preds.append((torch.sigmoid(model(x.to(device))) > umbral).float().cpu().numpy())
    return np.concatenate(preds)


def dice_por_paciente(preds, Y, P):
    res = {}
    for pid in np.unique(P):
        m = P == pid
        i = (preds[m] * Y[m]).sum(); s = preds[m].sum() + Y[m].sum()
        res[pid] = (2 * i + 1e-6) / (s + 1e-6)
    return res


def metricas(pred, msk):
    """Dice, IoU y cantidad de cortes vacíos con predicción (falsos positivos)."""
    inter = np.logical_and(pred, msk).sum()
    union = np.logical_or(pred, msk).sum()
    dice = 2 * inter / (pred.sum() + msk.sum() + 1e-6)
    iou = inter / (union + 1e-6)
    vacios = msk.sum(axis=(0, 1)) == 0
    fp = int(((pred.sum(axis=(0, 1)) > 0) & vacios).sum())
    return dice, iou, fp


@torch.no_grad()
def evaluar_volumen_completo(modelo, pids, pares, device=None, umbral=config.UMBRAL,
                             img_size=config.IMG_SIZE, batch=config.BATCH):
    """Evalúa cada volumen completo, sin y con posprocesamiento (mayor región 3D)."""
    device = device or obtener_device()
    modelo.eval()
    filas = []
    for pid in pids:
        img, _, _ = cargar(pares[pid]['img'])
        msk, _, _ = cargar(pares[pid]['msk'])
        msk = msk > 0
        img = normalizar_zscore(img)
        H, W, Z = img.shape

        X = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[:, None]
        X = F.interpolate(X, size=(img_size, img_size), mode='bilinear', align_corners=False)
        probs = []
        for i in range(0, len(X), batch):
            probs.append(torch.sigmoid(modelo(X[i:i + batch].to(device))).cpu())
        P = torch.cat(probs)
        P = F.interpolate(P, size=(H, W), mode='bilinear', align_corners=False)
        pred = P[:, 0].numpy().transpose(1, 2, 0) > umbral

        d0, i0, fp0 = metricas(pred, msk)                  # sin posprocesamiento
        d1, i1, fp1 = metricas(mayor_region(pred), msk)    # con posprocesamiento

        filas.append({'paciente': pid,
                      'Dice': round(d0, 4), 'Dice post': round(d1, 4),
                      'IoU': round(i0, 4), 'IoU post': round(i1, 4),
                      'FP': fp0, 'FP post': fp1})
    return pd.DataFrame(filas)
