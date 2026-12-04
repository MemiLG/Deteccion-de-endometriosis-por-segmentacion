"""Semilla, detección de GPU y helpers sueltos."""
import random

import nibabel as nib
import numpy as np
import torch

from . import config


def fijar_semilla(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def obtener_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def cargar(path):
    nii = nib.load(path)
    can = nib.as_closest_canonical(nii)          # reorienta a RAS: eje 2 = superior-inferior
    return can.get_fdata().astype(np.float32), nii, can
