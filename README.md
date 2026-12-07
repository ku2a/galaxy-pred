# Cazagalaxias · Proyecto 10

**Algoritmos y Arquitecturas para Procesado de Imágenes** · Grado en Ciencia de Datos e Inteligencia Artificial · Curso 2026–2027

**Equipo H:** Pablo Suárez Iglesias y Joaquín Negrete Saab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ku2a/galaxy-pred/blob/main/main_colab.ipynb)

> **¿Puede una máquina clasificar galaxias como los voluntarios de Galaxy Zoo?**
> Reto: ¿qué morfologías confunde la máquina? ¿Cuál es la galaxia más «rara» (la más alejada de todas)?

## El reto y la solución

Galaxy10 DECaLS reúne 17.736 galaxias de 256×256 píxeles etiquetadas en 10 morfologías por los voluntarios de Galaxy Zoo. Usamos un subconjunto equilibrado de **500 galaxias por clase (5.000 imágenes)** y no entrenamos ninguna red: los modelos preentrenados solo se usan como extractores de características, y encima van clasificadores ligeros (regresión logística, SVM, kNN).

Pipeline:

1. **Limpieza y equilibrado.** Quitamos 66 duplicados con un hash perceptual (dHash). Para bajar a 500 por clase hacemos un submuestreo estratificado (k-means con 50 estratos por clase) que conserva la distribución original (validado con Kolmogorov-Smirnov). La clase *Cigar* (333 imágenes) se completa con giros de 90° y volteos, y se guarda de qué original sale cada copia para que nunca cuente como vecina de sí misma.
2. **Segmentación.** Otsu + watershed y nos quedamos con la región central, para que estrellas y galaxias vecinas no contaminen los descriptores. Un SVM lineal sobre los píxeles pasa de 0,21 a 0,33 de accuracy (t-test pareado, p < 0,001).
3. **Apartado A · Características.** Descriptores clásicos (HOG, momentos de Hu, momentos de Zernike, FFT, LBP, Haralick/GLCM y momentos de color) y embeddings profundos (ResNet18, ConvNeXt-Tiny y CLIP ConvNeXt-Base-W de LAION-2B). Todos se comparan con la misma regresión logística y validación cruzada de 5 particiones, con su visualización t-SNE.
4. **Apartado B · Anotación semántica.** CLIP zero-shot con cinco estrategias de prompts (nombre de la clase, plantilla «a photo of a…», descripción visual, contexto astronómico y ensemble). Incluye matriz de confusión, 5 fallos comentados y una discusión de por qué CLIP rinde peor en imágenes científicas.
5. **Apartado C · Índice y reto.** kNN con FAISS (`IndexFlatIP` sobre vectores normalizados, es decir, similitud coseno; k = 7 por el método del codo, leave-one-out sin contar las copias aumentadas). La **rareza** de cada galaxia es su distancia media a los 7 vecinos. Comparamos los tiempos de la búsqueda exhaustiva con los de HNSW y dibujamos el mapa t-SNE.

## Resultados principales

**Comparación de descriptores** (5.000 imágenes segmentadas, validación cruzada de 5 particiones):

| Descriptor | Dim. | Reg. logística (accuracy) | Reg. logística (F1 macro) | kNN FAISS, k = 7 (accuracy) | kNN FAISS, k = 7 (F1 macro) |
|---|---:|---:|---:|---:|---:|
| **ConvNeXt-Tiny** (ImageNet-22k) | 768 | **0,677 ± 0,011** | **0,672** | **0,595** | **0,576** |
| CLIP ConvNeXt-Base-W (LAION-2B) | 640 | 0,672 ± 0,011 | 0,667 | 0,585 | 0,570 |
| ResNet18 (ImageNet) | 512 | 0,610 ± 0,015 | 0,605 | 0,517 | 0,502 |
| Momentos de Zernike | 25 | 0,490 ± 0,011 | 0,454 | 0,483 | 0,461 |
| Momentos de Hu | 7 | 0,427 ± 0,008 | 0,375 | 0,377 | 0,352 |
| HOG | 1568 | 0,425 ± 0,014 | 0,411 | 0,445 | 0,419 |

**CLIP zero-shot** (azar: accuracy 0,10, top-3 0,30):

| Estrategia de prompt | Accuracy | F1 macro | Top-3 |
|---|---:|---:|---:|
| V1 · Nombre de la clase | 0,180 | 0,099 | 0,373 |
| V2 · Plantilla «a photo of a…» | 0,146 | 0,070 | 0,469 |
| V3 · Descripción visual | 0,109 | 0,035 | 0,412 |
| V4 · Contexto astronómico | 0,138 | 0,067 | 0,403 |
| V5 · Ensemble | 0,116 | 0,037 | 0,468 |
| *Reg. logística sobre los mismos embeddings* | *0,672* | *0,667* | — |

**Índice FAISS** (ConvNeXt-Tiny, 5.000 vectores, mediana de 5 repeticiones):

| Búsqueda | Construcción | Consulta media | Accuracy | F1 macro |
|---|---:|---:|---:|---:|
| Exhaustiva (`IndexFlatIP`) | 1,1 ms | 53,3 µs | 0,595 | 0,576 |
| Aproximada (`IndexHNSWFlat`) | 371,6 ms | 35,8 µs | 0,595 | 0,576 |

### Respuesta al reto

- **Gana ConvNeXt-Tiny**, empatado con CLIP y unos 20 puntos por encima de los clásicos (el mejor clásico es Zernike, con solo 25 números).
- **El zero-shot no basta:** CLIP colapsa hacia una o dos clases (con V1, 3.787 de las 5.000 galaxias acaban en *Cigar*). La información sí está en el embedding (0,672 con regresión logística); lo que falla es el puente con el texto, porque el vocabulario de Galaxy Zoo casi no aparece en los datos de entrenamiento de CLIP.
- **¿Qué confunde la máquina?** Las espirales entre sí (barrada / cerrada / abierta: la barra o el enrollado son detalles de pocos píxeles), y *Round Smooth* funciona como cajón de sastre (recall 0,91, precisión 0,51). Lo mejor clasificado son las galaxias de canto sin bulbo (F1 0,83); lo peor, *Unbarred Loose Spiral* (F1 0,29) y *Disturbed* (F1 0,32).
- **La galaxia más rara** (CLIP sobre la imagen segmentada) es la **#3565**, una espiral abierta con dos estrellas rojas pegadas que el kNN toma por una fusión. Cuanto más rara es una galaxia, peor acierta el kNN: 74 % en el quintil más típico frente a 46 % en el más raro. *Merging* es la clase más rara de media y *Round Smooth* la más común.
- Con 5.000 vectores la búsqueda exhaustiva basta: HNSW da el mismo resultado pero tarda 372 ms en construirse.

## Dataset

- **Descarga (OneDrive):** [galaxias.zip](https://upm365-my.sharepoint.com/:u:/g/personal/pablo_suarez_alumnos_upm_es/IQBkx6fVZdq7QpPsAAFEtlgaAaOp38hQ8WZfqVaj4rDYm_Y?e=aqL8yy) · ≈ 2,7 GB. Contiene `data/Galaxy10_DECals.h5` (17.736 imágenes de 256×256×3 con sus etiquetas). El subconjunto de 500 por clase se construye en el cuaderno a partir de este fichero, con semilla fija.
- **Fuente original:** Galaxy10 DECaLS, de la librería [astroNN](https://astronn.readthedocs.io/en/latest/galaxy10.html) (Leung & Bovy). Copia en [Zenodo](https://zenodo.org/records/10845026) y en Hugging Face (`matthieulel/galaxy10_decals`).
  - Imágenes: DESI Legacy Imaging Surveys (DECaLS).
  - Etiquetas: Galaxy Zoo DECaLS (Walmsley et al., 2022, *MNRAS* 509, 3966).

Las imágenes no se suben a este repositorio; respetad la licencia y los agradecimientos que piden astroNN, Legacy Surveys y Galaxy Zoo.

## Reproducir los resultados

### En Google Colab (recomendado)

1. Abre el cuaderno con el botón **Open in Colab** de arriba.
2. Activa la GPU: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4)*. Sin GPU funciona igual, pero la extracción con las redes es mucho más lenta.
3. *Entorno de ejecución → Ejecutar todo*. El cuaderno:
   - instala lo que Colab no trae (`open_clip_torch`, `faiss-cpu`, `timm`);
   - descarga el `.zip` de OneDrive y lo descomprime en `data/` sin pasos manuales (si OneDrive fallara, descarga el `.h5` de Zenodo);
   - convierte el `.h5` a `.npy` y guarda en `data/cache/` las características y embeddings calculados, para no repetir el cómputo si se corta la sesión.

### En local

```bash
git clone https://github.com/ku2a/galaxy-pred.git
cd galaxy-pred

# Opción A: con uv (usa pyproject.toml y uv.lock)
uv sync

# Opción B: con pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

jupyter lab main_colab.ipynb
```

Hace falta Python ≥ 3.12 y unos 6 GB libres en disco (el `.h5` más su conversión a `.npy`). Para recalcular todo desde cero, pon `USE_CACHE = False` o borra `data/cache/`.

Las semillas son fijas, así que el subconjunto, las particiones y los t-SNE son reproducibles. Los tiempos de extracción y de consulta dependen de la máquina (los de las tablas son de una RTX 3050 Laptop y CPU de 16 hilos).

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `main_colab.ipynb` | Cuaderno principal, ejecutable de principio a fin en Colab y guardado con las salidas |
| `main.ipynb` | Versión de trabajo en local (lee los datos de Zenodo) |
| `requirements.txt` | Librerías usadas |
| `pyproject.toml`, `uv.lock` | Entorno local con `uv` |
| `presentacion/diapositivas.pdf` | Diapositivas de la presentación |
| `presentacion/guion.md` | Guion y tiempos de la presentación |
| `presentacion/figs/`, `presentacion/scripts/` | Figuras de las diapositivas y scripts que las generan |
| `data/` | Carpeta de datos (vacía en el repositorio; se llena al ejecutar el cuaderno) |

## Demo

Vídeo de la demo: [enlace al vídeo](https://drive.google.com/file/d/1QOavInJfjzY7fZ1jGdzguEn8vYJ61rie/view?usp=sharing)

## Presentación

Diapositivas: [`presentacion/diapositivas.pdf`](presentacion/diapositivas.pdf) (o `presentacion/diapositivas.html` en el navegador).
