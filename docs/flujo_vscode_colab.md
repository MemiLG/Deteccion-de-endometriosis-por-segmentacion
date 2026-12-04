# Cómo trabajar con VS Code + Colab

El código se edita en **VS Code** y se guarda en **GitHub**. Se ejecuta en **Colab**, que tiene GPU y acceso al Drive con el dataset.

| Dónde | Qué se hace |
|---|---|
| VS Code | Editar `src/*.py` y el notebook, hacer commit y push |
| GitHub | Guardar la versión oficial del código |
| Colab | Ejecutar el notebook (entrenar, evaluar, graficar) |

Hay dos tipos de cambios y llegan a Colab de forma distinta:

- **Cambios en `src/`** (las funciones): llegan **solos**. La primera celda del notebook hace `git pull`.
- **Cambios en el notebook** (las celdas): **no llegan solos**. Hay que copiar la celda a mano (Opción A) o volver a abrir el notebook desde GitHub (Opción B).

---

## 0. Configuración inicial (una sola vez)

1. El repo tiene que ser **público** para que Colab lo pueda clonar sin token.
   Si es privado: GitHub → Settings → General → *Change visibility*.
2. En Colab: **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4)**.
3. La **primera celda** del notebook tiene que ser esta (clona o actualiza el repo y activa la recarga automática):

   ```python
   import os, sys, importlib

   REPO_URL = "https://github.com/MemiLG/Deteccion-de-endometriosis-por-segmentacion"
   REPO_DIR = "/content/tp-deteccion-endometriosis"

   if os.path.exists(REPO_DIR):
       !git -C {REPO_DIR} pull
   else:
       !git clone {REPO_URL} {REPO_DIR}

   sys.path.insert(0, REPO_DIR)

   sys.modules["imp"] = importlib   # parche: Python 3.13 ya no tiene 'imp'
   %load_ext autoreload
   %autoreload 2
   ```

4. La **segunda celda** monta el Drive e importa los módulos de `src/`. Sin ella aparecen errores como `NameError: name 'data' is not defined`.

---

## 1. Cambiar algo en `src/` (funciones)

1. En VS Code, editar el archivo de `src/` que corresponda.
2. Commit y push desde la terminal:
   ```bash
   git add src/
   git commit -m "Describir el cambio"
   git push
   ```
3. En Colab, volver a correr la **primera celda** (hace `git pull`).
4. Listo: gracias a `%autoreload 2`, la próxima vez que se llame a la función se usa la versión nueva. No hace falta reiniciar el entorno.
   *Si algo no se actualiza:* **Entorno de ejecución → Reiniciar sesión** y correr todo desde arriba.

---

## 2. Cambiar una celda del notebook

### Opción A: copiar y pegar la celda (la que usamos normalmente)

Sirve para seguir usando el mismo notebook de Colab sin reabrirlo.

**Si la celda se cambió en VS Code:**
1. Editar la celda en VS Code y guardar (`Ctrl+S`).
2. Commit y push:
   ```bash
   git add "notebooks/Detección_de_Endometriosis.ipynb"
   git commit -m "Describir el cambio"
   git push
   ```
3. En VS Code, copiar el contenido de la celda (clic en la celda, `Ctrl+A`, `Ctrl+C`).
4. En Colab, ir a la misma celda, seleccionar todo su contenido y pegar (`Ctrl+V`).
5. Correr esa celda. Si la celda define algo que usan otras más abajo, correr también esas.

**Si la celda se cambió en Colab** (para que el repo no quede atrasado):
1. En Colab, copiar el contenido de la celda cambiada.
2. En VS Code, abrir el notebook, pegarlo en la misma celda y guardar.
3. Commit y push (igual que arriba).

> ⚠️ Si se cambiaron muchas celdas, es fácil olvidarse de alguna. En ese caso conviene la Opción B.

### Opción B: abrir el notebook desde GitHub

Trae el notebook completo tal como está en el repo, sin copiar nada.

1. Asegurarse de que los cambios estén pusheados (`git push`).
2. En Colab: **Archivo → Abrir notebook → pestaña GitHub**.
3. Escribir `MemiLG`, elegir el repo `Deteccion-de-endometriosis-por-segmentacion`, la rama `main` y el archivo `notebooks/Detección_de_Endometriosis.ipynb`.
4. Activar la GPU (paso 0.2): el notebook recién abierto puede no tenerla.
5. Correr las celdas desde arriba.
6. *(Opcional)* **Archivo → Guardar una copia en Drive** para tenerlo a mano.
   Esa copia **no se actualiza sola**: la próxima vez volver a abrirlo desde GitHub.

> ⚠️ No usar **Archivo → Guardar una copia en GitHub** desde Colab: hace un commit automático. Los commits se hacen a mano desde VS Code.

---

## 3. Problemas comunes

| Problema | Causa | Solución |
|---|---|---|
| `NameError: name 'data' is not defined` (o `model`, `train`, `config`…) | No se corrió la segunda celda, o es una versión vieja sin `from src import ...` | Correr las celdas 1 y 2. Si sigue, pegar la versión actual de la celda 2 |
| `ModuleNotFoundError: No module named 'src'` | No se corrió la primera celda, o el clonado falló | Correr la celda 1 y revisar que no muestre errores de `git` |
| El `git clone` pide usuario o contraseña | El repo es privado | Hacerlo público (paso 0.1) |
| Un cambio en `src/` no aparece en Colab | Falta el push o el `git pull` | Push en VS Code y volver a correr la celda 1. Si sigue, reiniciar la sesión |
| VS Code no muestra cambios en el notebook | VS Code tiene en memoria la versión vieja | `Ctrl+Shift+P` → **File: Revert File** (o cerrar y abrir el archivo). **No guardar antes**, o se pisan los cambios |
| Aparecen archivos `__pycache__` o `.pyc` en `git status` | Archivos que genera Python | Ya están en `.gitignore`; no agregarlos |

---

## Resumen rápido

```
Cambié src/       →  push  →  Colab: correr celda 1
Cambié una celda  →  push  →  Colab: pegar la celda (A)  o  abrir desde GitHub (B)
Cambié en Colab   →  copiar la celda a VS Code  →  push
```
