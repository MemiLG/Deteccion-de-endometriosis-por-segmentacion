"""Limpieza, normalización, transformaciones, augmentations y posprocesamiento."""
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
from scipy import ndimage

from . import config
from .utils import cargar


def normalizar_zscore(img):
    """z-score por paciente."""
    return (img - img.mean()) / (img.std() + 1e-8)


def preprocesar(pid, pares, rng, img_size=config.IMG_SIZE, frac_vacios=config.FRAC_VACIOS):
    img, _, _ = cargar(pares[pid]['img'])
    msk, _, _ = cargar(pares[pid]['msk'])
    if img.shape != msk.shape:
        print(f"  {pid}: shapes distintos {img.shape} vs {msk.shape}, se omite"); return None, None
    img = normalizar_zscore(img)
    msk = (msk > 0).astype(np.float32)
    tiene = msk.any(axis=(0, 1))
    con, sin = np.where(tiene)[0], np.where(~tiene)[0]
    n_sin = int(round(frac_vacios * len(sin)))
    sin = rng.choice(sin, size=n_sin, replace=False) if n_sin > 0 else np.array([], dtype=int)
    zs = np.sort(np.concatenate([con, sin])).astype(int)
    X = torch.from_numpy(np.ascontiguousarray(img[:, :, zs].transpose(2, 0, 1)))[:, None]
    Y = torch.from_numpy(np.ascontiguousarray(msk[:, :, zs].transpose(2, 0, 1)))[:, None]
    X = F.interpolate(X, size=(img_size, img_size), mode='bilinear', align_corners=False)
    Y = F.interpolate(Y, size=(img_size, img_size), mode='nearest')
    return X.numpy().astype(np.float32), Y.numpy().astype(np.float32)


def generar_npy(split, pares, out_dir=config.OUT_DIR, seed=config.SEED,
                img_size=config.IMG_SIZE, frac_vacios=config.FRAC_VACIOS):
    """Preprocesa cada split y guarda X_/Y_/P_{nombre}.npy en out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    for nombre, lista in split.items():
        Xs, Ys, Ps = [], [], []
        for pid in lista:
            X, Y = preprocesar(pid, pares, rng, img_size, frac_vacios)
            if X is None: continue
            Xs.append(X); Ys.append(Y); Ps += [pid] * len(X)
        X, Y, P = np.concatenate(Xs), np.concatenate(Ys), np.array(Ps)
        for k, arr in zip('XYP', (X, Y, P)):
            np.save(os.path.join(out_dir, f'{k}_{nombre}.npy'), arr)
        print(f"{nombre}: {X.shape} | cortes con útero: {int((Y.sum(axis=(1, 2, 3)) > 0).sum())}")


def aumentar(x, y, rot_max=config.ROT_MAX, brillo=config.BRILLO, contraste=config.CONTRASTE):
    if random.random() < 0.5:                                   # flip horizontal
        x, y = torch.flip(x, dims=[2]), torch.flip(y, dims=[2])
    ang = random.uniform(-rot_max, rot_max)                     # rotación leve
    x = TVF.rotate(x, ang, interpolation=TVF.InterpolationMode.BILINEAR, fill=[float(x.min())])
    y = TVF.rotate(y, ang, interpolation=TVF.InterpolationMode.NEAREST, fill=[0.0])
    x = x * random.uniform(1 - contraste, 1 + contraste) + random.uniform(-brillo, brillo)
    return x, y


def mayor_region(pred):
    """Se queda solo con la región conectada (en 3D) más grande."""
    etiquetas, n = ndimage.label(pred)
    if n <= 1:
        return pred
    tamanos = ndimage.sum(pred, etiquetas, range(1, n + 1))
    return etiquetas == (np.argmax(tamanos) + 1)
