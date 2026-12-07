"""Reconstruye el subconjunto equilibrado (500 por clase) y su segmentación ejecutando
las mismas celdas del cuaderno, y guarda en data/cache/presentacion.npz lo que necesitan
las figuras de las diapositivas.

Uso (desde la raíz del repositorio, con los datos ya descargados por el cuaderno):
    python presentacion/scripts/preparar_datos.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
NOTEBOOK = "main_colab.ipynb"

# Celdas del cuaderno que se ejecutan, identificadas por un fragmento de su código
MARCADORES = [
    "from sklearn.metrics import accuracy_score, silhouette_score",  # imports
    "def dataset_fingerprint",          # utilidades y caché
    "def compute_dhash_from_array",     # duplicados
    "duplicates = find_duplicates_in_arrays",
    "def compute_summary_features",
    "def stratified_subsample",
    "TARGET_COUNT = 500",
    "images, labels = balanced_images, balanced_labels",
    "label_names = [",
    "def watershed_markers",
]

cells = ["".join(c["source"]) for c in json.load(open(NOTEBOOK))["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__nb__"}
for marca in MARCADORES:
    src = next(c for c in cells if marca in c)
    src = src.replace("show_duplicates(images, labels, duplicates, num_examples=3)", "")
    print(f"▶ {marca}", flush=True)
    exec(compile(src, NOTEBOOK, "exec"), ns)

images, labels, seg = ns["images"], ns["labels"], ns["segmented_images"]
fp = ns["dataset_fingerprint"](seg, labels)
print("huella segmentada:", fp, "| huella original:", ns["dataset_fingerprint"](images, labels))
# Clave de caché de las características segmentadas en data/cache
if fp != "36676d0375":
    sys.exit("La reconstrucción no coincide con la caché del cuaderno; no se generan figuras.")

# Índices en el .h5 original (balanced_source apunta al conjunto sin duplicados)
mask = ns["mask"]
orig_idx = np.where(mask)[0][ns["balanced_source"]]
np.savez_compressed(
    "data/cache/presentacion.npz",
    labels=labels,
    source=ns["balanced_source"],
    augmented=ns["balanced_augmented"],
    orig_idx=orig_idx,
    images=np.asarray(images),
    segmented=np.asarray(seg),
    fp=fp,
)
print("guardado data/cache/presentacion.npz")
