"""Arquitectura (UNet con encoder ResNet34) y función de pérdida."""
import segmentation_models_pytorch as smp
import torch.nn as nn

from .utils import obtener_device


def crear_modelo(device=None, encoder_weights='imagenet'):
    device = device or obtener_device()
    return smp.Unet(encoder_name='resnet34', encoder_weights=encoder_weights,
                    in_channels=1, classes=1).to(device)


dice_loss = smp.losses.DiceLoss(mode='binary', from_logits=True)
bce_loss = nn.BCEWithLogitsLoss()


def criterio(logits, y):
    return dice_loss(logits, y) + bce_loss(logits, y)
