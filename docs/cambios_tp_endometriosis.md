# 🩺 TP Detección de Endometriosis: qué cambiamos y por qué


## 🎯 1. ¿Qué hace este proyecto?

Entrenamos una **red neuronal** que mira una **resonancia magnética de la pelvis** y **pinta, píxel por píxel, dónde está el útero**. A esa tarea se la llama **segmentación**.

🧩 ¿Por qué el útero, si el tema es la endometriosis? Porque es un **primer paso**: para buscar lesiones (por ejemplo en los ovarios), primero hay que poder ubicar los órganos de la pelvis de forma automática. **El modelo no diagnostica endometriosis**: localiza el útero.

---

## 📖 2. Mini glosario (para no perderse)

| Palabra | Qué significa |
|---|---|
| 🧲 **Resonancia (MRI)** | Un estudio médico que "fotografía" el interior del cuerpo en 3D |
| 🧊 **Volumen** | La resonancia completa: un bloque 3D de imágenes |
| 🍞 **Corte** | Una "rebanada" 2D del volumen, como una feta de pan |
| 🎨 **Máscara** | Un dibujo hecho por un especialista que marca dónde está el útero (1 = útero, 0 = fondo). Es la "respuesta correcta" |
| 📸 **Secuencia** | Cada tipo de "foto" que saca el resonador. Cada una resalta cosas distintas |
| 🧠 **UNet** | El tipo de red neuronal que usamos, especializada en "pintar" imágenes |
| 🏗️ **ResNet34** | La primera mitad de la UNet (el *encoder*), que ya viene entrenada para reconocer bordes y formas |
| 🎯 **Dice** | Nota de 0 a 1 que mide cuánto se superpone lo que pintó la red con la máscara real. 1 = perfecto |
| 📐 **IoU** | Otra nota de superposición, parecida al Dice pero más exigente (siempre da un poco menos) |

---

## 🗂️ 3. El conjunto de datos y por qué lo cambiamos

### 📦 El dataset: UT-EndoMRI

- Son resonancias de pelvis de pacientes con sospecha de endometriosis, publicadas en Zenodo junto con un paper en *Scientific Data* (2025).
- Traen **máscaras dibujadas por especialistas** de útero, ovarios y endometriomas. Por eso sirve para segmentación.
- Tiene dos partes: **D1** (51 pacientes, pocas secuencias) y **D2** (82 pacientes, 4 secuencias, un solo anotador). Usamos solo **D2** porque tiene más secuencias y las máscaras son consistentes (las hizo una sola persona).
- En nuestro Drive aparecen **74 carpetas** de pacientes de D2 (no las 82 del dataset completo).

### 📸 Las secuencias: T2 y T2FS

El resonador saca varias "fotos" del mismo cuerpo, cada una con una configuración distinta:

- **T2** 💧: los líquidos se ven brillantes. Es muy buena para ver el útero.
- **T2FS** 🌑: es la misma T2 pero con la **grasa "apagada"** (FS = *fat suppressed*). La grasa se ve oscura; el útero se sigue viendo bien.

### 🔄 El cambio: de T2 a T2FS (el cambio más importante)

**Cómo estaba:** el notebook original usaba **T2**. Se había elegido porque es la secuencia clásica para ver el útero, pero **sin comprobar** sobre qué imagen estaban dibujadas las máscaras.

**Qué descubrimos** 🔍:
1. Solo **39 pacientes** tenían T2 + máscara de útero.
2. Al revisar, en **25 de esos 39 la imagen y la máscara tenían tamaños distintos** (por ejemplo, la imagen tenía 68 cortes y la máscara 34). Así no se pueden superponer: sería como calcar un dibujo sobre una foto de otro tamaño.
3. En los 25 casos, la única secuencia del mismo tamaño que la máscara era **T2FS**.

**Conclusión:** 🎯 **las máscaras se dibujaron sobre la T2FS**, no sobre la T2. Con T2 solo nos quedaban **14 pacientes útiles**: muy pocos.

**Qué hicimos:** cambiamos a **T2FS para todos los pacientes** y agregamos un control que verifica, paciente por paciente, que imagen y máscara tengan el mismo tamaño.

| | Con T2 | Con T2FS ✅ |
|---|---|---|
| Pacientes utilizables | 14 | **60** |
| Pacientes descartados por tamaño distinto | 25 | **0** |

💡 **Por qué importa:** pasamos a tener **4 veces más datos**, y todos los pacientes usan la misma secuencia (no se mezclan "fotos" distintas). El **modelo no cambió**: solo cambió qué archivo se lee de cada paciente.

🛠️ Además, la carpeta de resultados pasó a llamarse `procesado_T2FS_ut`, para no mezclar los archivos nuevos con los viejos de T2.

---

## 🔧 4. Problemas de configuración que cambiamos

### 💾 Se pisaron archivos de modelos
- **Qué pasó:** al probar mejoras, un entrenamiento nuevo **sobrescribió** el modelo base, porque todos se guardaban con el mismo nombre (`unet_resnet34_ut.pt`).
- **Solución:** agregamos una variable `NOMBRE` en la celda de hiperparámetros. Ahora cada prueba guarda **sus propios archivos**:
  - `unet_{NOMBRE}.pt` (el modelo)
  - `historial_{NOMBRE}.json` (los números de cada época)
  - `curvas_{NOMBRE}.png` (los gráficos)
- Para no perder nada, se **reentrenó el modelo base** con `NOMBRE = 'base'`.

---

## 🏗️ 5. Cómo funciona el proceso (resumen)

1. 📥 **Leer** las resonancias T2FS y las máscaras desde Drive.
2. 🧹 **Preprocesar** cada paciente:
   - **Normalizar** las intensidades (z-score), porque cada resonador usa una escala distinta.
   - **Cortar** el volumen 3D en cortes 2D.
   - Guardar **todos los cortes con útero** y solo el **20% de los cortes sin útero** (si se guardaran todos, la red aprendería que "casi nunca hay nada").
   - Llevar todo a **256×256** píxeles.
3. ✂️ **Dividir por paciente**: 42 para entrenar, 9 para validar y 9 para el test final.
   - ❗ Se divide **por paciente** y no por corte porque los cortes vecinos de una misma persona son casi iguales: si uno quedara en entrenamiento y otro en test, el resultado saldría inflado.
4. 🔀 **Aumentación**: en cada época los cortes se espejan, se giran un poco y se les cambia el brillo, para que la red aprenda la forma del útero en vez de memorizar imágenes.
5. 🧠 **Entrenar** la UNet con encoder ResNet34 (preentrenado en ImageNet) durante 40 épocas.
6. 📊 **Evaluar** con pacientes que la red nunca vio.

| Datos preprocesados | Cortes | Cortes con útero |
|---|---|---|
| Entrenamiento (42 pacientes) | 633 | 419 |
| Validación (9 pacientes) | 129 | 81 |
| Test (9 pacientes) | 132 | 82 |

---

## ✅ 6. Prueba de control (sobreajuste)

Antes del entrenamiento real, entrenamos la red con **solo 2 pacientes** y le pedimos que los "memorice".

- 🎯 **Resultado:** Dice de **0,976** (casi perfecto).
- 💡 **Por qué se hace:** si la red no puede ni memorizar 2 pacientes, hay un error en el código o en los datos. Así se detecta en minutos, en vez de descubrirlo después de un entrenamiento largo.

---

## 🧪 7. Pruebas para mejorar el modelo

La regla que usamos: **cambiar una sola cosa por vez** y compararla con el modelo base usando la **validación** (nunca el test). Como entrenar dos veces lo mismo ya da diferencias de ±0,02 por azar, solo contamos como mejora real algo de **+0,02 o más**.

| # | Prueba | Qué se cambió | Mejor Dice validación | ¿Mejoró? |
|---|---|---|---|---|
| 0 | 🟦 **Base** | Configuración original | **0,824** | — (modelo final) |
| 1 | 🔄 Aumentación fuerte | Rotación 10° → 15°, brillo y contraste 0,10 → 0,15–0,20 | 0,816 | ❌ No |
| 2 | 🎚️ Umbral | Probar 0,3 / 0,4 / 0,5 / 0,6 / 0,7 en vez de 0,5 | Diferencias de ±0,002 | ❌ No |
| 3 | 📉 Scheduler | Bajar el learning rate cuando el Dice se estanca | 0,810 | ❌ No |
| 4 | ✨ Posprocesamiento | Quedarse con la región conectada más grande | +0,008 en test | ✅ Sí, leve |

### 🔍 Qué nos dice cada prueba

- **1. Aumentación fuerte:** las curvas del modelo base mostraban un sobreajuste **leve** (la red mejoraba con los pacientes que ya vio, pero no con los nuevos). Más aumentación no ayudó porque ese sobreajuste era chico.
- **2. Umbral:** la red da probabilidades muy cercanas a 0 o a 1, es decir, está "segura" de lo que predice, así que mover el corte casi no cambia nada.
- **3. Scheduler:** el Dice ya se estancaba en ~0,80–0,82 desde la época 15. Bajar el learning rate no logró pasar ese techo.
- **4. Posprocesamiento:** se explica en la sección 9 👇

💡 **Conclusión de las pruebas:** con 42 pacientes, el límite lo pone **la cantidad de datos**, no los ajustes de la red.

---

## 📊 8. Resultados en test

### 🔹 Test con cortes seleccionados (como en el entrenamiento)

Con el modelo final (`unet_base.pt`): **Dice global 0,814**.

| Paciente | Dice |
|---|---|
| D2-001 | 0,834 |
| D2-007 | 0,820 |
| D2-008 | 0,728 |
| D2-014 | 0,828 |
| D2-015 | 0,828 |
| D2-017 | 0,833 |
| D2-050 | 0,858 |
| D2-060 | 0,810 |
| D2-075 | 0,777 |

✅ Es parecido al de validación (0,824), lo que indica que el modelo **generaliza**: le va igual de bien con pacientes que nunca vio.

> ℹ️ Hubo un primer resultado de 0,829 en test, pero era de un modelo que después se pisó (ver sección 4). El número que vale es **0,814**.

### 🔹 Test con el volumen completo (la medición más realista)

Hasta acá se evaluaba solo con los cortes guardados (los que tienen útero + 20% de los vacíos). En la evaluación final:
- se usan **todos los cortes** de cada paciente, como pasaría si un médico usara el modelo con la resonancia entera;
- la predicción se agranda al **tamaño original** de la resonancia y se compara contra la máscara real tal cual la dibujó el especialista.

| | Resultado |
|---|---|
| 🎯 Dice | 0,792 ± 0,074 |
| 📐 IoU | 0,661 ± 0,093 |
| ⚠️ Cortes sin útero donde la red marcó algo | 21 |

📉 Da un poco menos que 0,814 porque ahora entran todos los cortes vacíos, y en algunos la red marca algo donde no hay útero (**falsos positivos**).

---

## ✨ 9. Posprocesamiento: quedarse con la región más grande

**El problema:** a veces la red marca, además del útero, **manchitas sueltas** en otros lugares.

**La idea:** el útero es **un solo órgano**, así que en la predicción 3D nos quedamos solo con la **región conectada más grande** y descartamos todo lo que está separado.

**Por qué conviene:** no hay que reentrenar nada, se aplica en segundos y es una técnica estándar en segmentación médica.

| | Sin posprocesamiento | Con posprocesamiento |
|---|---|---|
| 🎯 Dice | 0,792 ± 0,074 | **0,800 ± 0,078** |
| 📐 IoU | 0,661 ± 0,093 | **0,673 ± 0,099** |
| ⚠️ Cortes vacíos con predicción | 21 | **13** |

| Paciente | Dice | Dice post | IoU | IoU post | FP | FP post |
|---|---|---|---|---|---|---|
| D2-075 | 0,617 | 0,617 | 0,446 | 0,446 | 1 | 0 |
| D2-008 | 0,749 | 0,749 | 0,599 | 0,599 | 1 | 1 |
| D2-014 | 0,832 | 0,832 | 0,712 | 0,712 | 3 | 3 |
| D2-015 | 0,819 | 0,830 | 0,694 | 0,709 | 4 | 1 |
| D2-017 | 0,839 | 0,839 | 0,723 | 0,723 | 0 | 0 |
| D2-060 | 0,786 | 0,788 | 0,647 | 0,650 | 6 | 6 |
| D2-001 | 0,858 | 0,858 | 0,752 | 0,752 | 0 | 0 |
| D2-007 | 0,834 | 0,865 | 0,715 | 0,762 | 2 | 0 |
| D2-050 | 0,793 | 0,826 | 0,658 | 0,703 | 4 | 2 |

*(FP = cortes sin útero en los que la red marcó algo)*

🔍 **Qué se ve:**
- ✅ Mejoraron **D2-007, D2-050 y D2-015**, que tenían manchitas sueltas. **Ningún paciente empeoró.**
- ⚠️ Los falsos positivos que quedan (por ejemplo, 6 en D2-060) están **pegados al útero**: la red "estira" el útero a los cortes de arriba o de abajo. Como forman parte de la misma región, este método no los puede quitar.
- 💡 La mejora es chica (+0,008), pero es **real**: es el mismo modelo evaluado dos veces, así que la diferencia no viene del azar.

---

## 🧐 10. Casos para la discusión

- **D2-075** 🌀 (Dice 0,62): el peor caso. La red acierta el centro del útero pero **no marca una extensión de forma irregular** que sí tiene la máscara real. 👉 **El modelo falla con formas irregulares.**
- **D2-008** 🔁 (Dice 0,75): es de los más difíciles **en todas las evaluaciones**, con todos los modelos probados. Es un paciente difícil, no un error de un modelo en particular.
- 🫧 La red **distingue bien el útero de la vejiga** (que se ve muy brillante por el líquido) y no la marca.

---

## 🏁 11. Resultado final

> 🎉 **UNet con encoder ResNet34 + posprocesamiento por mayor región conectada**
> Evaluada sobre el volumen completo de 9 pacientes de test:
> **Dice 0,80 ± 0,08 · IoU 0,67 ± 0,10**

---

## ⚠️ 12. Limitaciones 

- 👥 **Pocos pacientes:** 60 en total, 42 para entrenar. Es probablemente lo que más limita el resultado.
- 🏥 Todos los datos vienen de **un solo hospital y un solo resonador**: no sabemos cómo funcionaría con otros equipos.
- ✏️ Las máscaras las hizo **un solo especialista**: no hay forma de medir cuánto variaría con otro.
- 🍞 La red trabaja **corte por corte (2D)**, sin mirar los cortes vecinos. Eso explica en parte que "estire" el útero a cortes donde ya no está.
- 🩺 **Segmentar el útero no es diagnosticar endometriosis.** Es un primer paso para localizar los órganos de la pelvis.

---

<!--## 🚀 13. Trabajo futuro

- 🥚 Agregar los **ovarios como segunda clase** (es donde aparecen los endometriomas).
- 🧊 Probar un modelo **3D**, que mire varios cortes a la vez.
- 📚 Sumar los pacientes de **D1** o de otros datasets para tener más datos.

---

## 📁 14. Archivos que quedaron en Drive (`procesado_T2FS_ut`)

| Archivo | Qué es |
|---|---|
| `split.json` | Qué pacientes quedaron en entrenamiento, validación y test |
| `X_*.npy`, `Y_*.npy`, `P_*.npy` | Cortes preprocesados, máscaras y paciente de cada corte |
| `unet_base.pt` ⭐ | **Modelo final** |
| `historial_base.json`, `curvas_base.png` | Números y gráficos del entrenamiento final |
| `unet_aug_fuerte.pt`, `unet_scheduler.pt` | Modelos de las pruebas de mejora |
| `historial_scheduler.json`, `curvas_scheduler.png` | Gráficos de la prueba del scheduler |
| `predicciones_test.png` | Figura: resonancia, máscara real y predicción |
| `evaluacion_volumen_completo.csv` | Tabla de Dice e IoU por paciente (volumen completo) |
| `evaluacion_volumen_completo_post.csv` | La misma tabla, con y sin posprocesamiento |
| ⚠️ `unet_resnet34_ut.pt`, `historial.json`, `curvas.png` | Archivos **viejos que se pisaron**: no usar en el informe |
-->