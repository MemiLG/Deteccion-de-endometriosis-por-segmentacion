"""Rutas e hiperparámetros por defecto (celdas 1, 8 y 10 del notebook)."""
import os

# Rutas
DATA_DIR = '/content/drive/MyDrive/TP IA - Detección de Endometriosis/Dataset - Endometriosis/UT-EndoMRI'
D2_DIR = os.path.join(DATA_DIR, 'D2_TCPW')
OUT_DIR = os.path.join(DATA_DIR, 'procesado_T2FS_ut')

# Reproducibilidad
SEED = 42

# División train / val / test (el resto va a test)
FRAC_TRAIN = 0.70
FRAC_VAL = 0.15

# Preprocesamiento
IMG_SIZE = 256        # todos los cortes se llevan a 256x256 píxeles
FRAC_VACIOS = 0.20    # 20% de los cortes SIN útero de cada paciente

# Entrenamiento
BATCH = 16            # cortes por lote
ROT_MAX = 10          # grados de rotación máxima
BRILLO = 0.10         # desplazamiento de intensidad (sobre imagen z-score)
CONTRASTE = 0.10      # factor multiplicativo ±10%
EPOCAS = 40
LR = 1e-4             # Adam; bajo porque el encoder ya viene preentrenado
UMBRAL = 0.5
NOMBRE = 'base'
