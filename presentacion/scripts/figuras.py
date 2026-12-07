"""Figuras de las diapositivas (tema oscuro), a partir de la caché del cuaderno.

Requiere haber ejecutado antes el cuaderno (data/cache/) y presentacion/scripts/preparar_datos.py.
Recalcula el kNN de FAISS igual que el apartado C y comprueba que salen los mismos números
que en el cuaderno antes de dibujar nada.

Uso (desde la raíz del repositorio):
    python presentacion/scripts/figuras.py
"""
import glob
import os

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
OUT = "presentacion/figs"
os.makedirs(OUT, exist_ok=True)
FP = "36676d0375"   # huella del conjunto segmentado (clave de la caché del cuaderno)
K = 7

# ---------------------------------------------------------------- estilo
BG, FG, DIM, FAINT = "#000000", "#e9e6df", "#8a8780", "#2a2926"
ACCENT = "#f0b25a"   # ámbar: el color del núcleo de una galaxia
GOOD, BAD = "#7fc8a9", "#e5707a"
CLASS_COLORS = ["#e5707a", "#f0b25a", "#f4e3b5", "#c9b48a", "#b98cd9",
                "#6fa8dc", "#7fc8a9", "#4f7fb0", "#d9d9d9", "#8fd3e8"]
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
    "axes.edgecolor": FAINT, "font.family": "JetBrains Mono", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

SHORT = ["Disturbed", "Merging", "Round Smooth", "In-between Round", "Cigar Smooth",
         "Barred Spiral", "Tight Spiral", "Loose Spiral", "Edge-on sin bulbo", "Edge-on con bulbo"]


def es(x, nd=2):
    """Número con coma decimal, como en las diapositivas."""
    return f"{x:.{nd}f}".replace(".", ",")


COMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("  ·", name)


def crop(img, size=168):
    h, w = img.shape[:2]
    t, l = (h - size) // 2, (w - size) // 2
    return img[t:t + size, l:l + size]


# ---------------------------------------------------------------- datos
d = np.load("data/cache/presentacion.npz")
labels, source, images, seg = d["labels"], d["source"], d["images"], d["segmented"]
n_classes = 10


def l2_normalize(X):
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def prepare_knn(X):
    X = StandardScaler().fit_transform(np.nan_to_num(np.asarray(X, dtype=np.float32)))
    return np.ascontiguousarray(l2_normalize(X), dtype=np.float32)


knn_extra = int(np.unique(source, return_counts=True)[1].max())


def knn(X, k=K):
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)
    sims, nbrs = index.search(X, k + knn_extra)
    valid = (nbrs >= 0) & (source[nbrs] != source[:, None])   # ni ella misma ni sus copias aumentadas
    first = np.argsort(~valid, axis=1, kind="stable")[:, :k]
    nbrs, sims = np.take_along_axis(nbrs, first, 1), np.take_along_axis(sims, first, 1)
    votes = np.zeros((len(nbrs), n_classes))
    np.add.at(votes, (np.arange(len(nbrs))[:, None], labels[nbrs]), sims)
    return votes.argmax(1), nbrs, sims


convnext = np.load(f"data/cache/convnext_tiny_in22k_{FP}.npy")[:, 384:]   # última capa (768)
clip = np.load(glob.glob(f"data/cache/clip_convnext_base_w_*_{FP}.npy")[0])

cnx_pred, cnx_nbrs, cnx_sims = knn(prepare_knn(convnext))
clip_pred, clip_nbrs, clip_sims = knn(prepare_knn(clip))
rareza = 1 - clip_sims.mean(1)

acc = accuracy_score(labels, cnx_pred)
f1 = f1_score(labels, cnx_pred, average="macro")
rarest = np.argsort(rareza)[::-1]
print(f"kNN ConvNeXt-Tiny: acc {acc:.3f}  F1 {f1:.3f}  | más rara: #{rarest[0]} ({rareza[rarest[0]]:.3f})")
assert round(acc, 3) == 0.595 and round(f1, 3) == 0.576, "no coincide con el cuaderno"
assert rarest[0] == 3565, "no coincide con el cuaderno"

# ---------------------------------------------------------------- 1. un ejemplo por clase (el mismo que en el cuaderno)
fig, axes = plt.subplots(2, 5, figsize=(15, 6.9))
for c, ax in enumerate(axes.flat):
    ax.imshow(crop(images[np.where(labels == c)[0][0]], 176))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{c}  {SHORT[c]}", fontsize=12, color=FG, loc="left", pad=6)
fig.subplots_adjust(wspace=0.06, hspace=0.18)
save(fig, "clases.png")

# ---------------------------------------------------------------- 2. segmentación
seg_examples = [868, 3565, 4002, 871]
fig, axes = plt.subplots(2, len(seg_examples), figsize=(3.2 * len(seg_examples), 6.6))
for j, i in enumerate(seg_examples):
    for r, im in enumerate([images[i], seg[i]]):
        ax = axes[r, j]
        ax.imshow(crop(im, 180))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(FAINT)
    axes[0, j].set_title(f"#{i} · {SHORT[labels[i]]}", fontsize=10, color=DIM, loc="left")
axes[0, 0].set_ylabel("original", fontsize=11, color=DIM)
axes[1, 0].set_ylabel("Otsu + watershed", fontsize=11, color=DIM)
fig.subplots_adjust(wspace=0.05, hspace=0.06)
save(fig, "segmentacion.png")

# ---------------------------------------------------------------- 3. t-SNE (CLIP) por familia morfológica
tsne = np.load(glob.glob(f"data/cache/tsne2d_clip_convnext_base_w_{FP}_*.npy")[0])
tsne_idx = np.random.default_rng(42).choice(len(labels), size=len(labels), replace=False)
tl = labels[tsne_idx]
FAMILIAS = [("De canto (8, 9)", [8, 9], "#8fd3e8"), ("Lisas (2, 3, 4)", [2, 3, 4], "#f4e3b5"),
            ("Espirales (5, 6, 7)", [5, 6, 7], "#6f8fdc"), ("Fusión / perturbada (0, 1)", [0, 1], "#e5707a")]
fig, ax = plt.subplots(figsize=(10, 8.2))
for nombre, cls, color in FAMILIAS:
    m = np.isin(tl, cls)
    ax.scatter(*tsne[m].T, s=6, color=color, alpha=0.8, linewidths=0, label=nombre)
# La leyenda va en la diapositiva (HTML)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "tsne_clases.png")

# ---------------------------------------------------------------- 4. t-SNE coloreado por rareza
rare_cmap = LinearSegmentedColormap.from_list("rareza", ["#1b1a18", "#5a5248", ACCENT, "#fff1d0"])
r = rareza[tsne_idx]
order = np.argsort(r)
fig, ax = plt.subplots(figsize=(10, 8.2))
sc = ax.scatter(*tsne[order].T, c=r[order], cmap=rare_cmap, s=6, linewidths=0)
top8 = set(rarest[:8].tolist())
pos = {g: p for p, g in enumerate(tsne_idx)}
for g in rarest[:8]:
    x, y = tsne[pos[g]]
    ax.scatter(x, y, s=120, facecolors="none", edgecolors=FG, linewidths=1)
x, y = tsne[pos[3565]]
ax.annotate("#3565", (x, y), xytext=(x + 14, y + 12), color=ACCENT, fontsize=13,
            arrowprops=dict(arrowstyle="-", color=ACCENT, lw=1))
cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01)
cb.outline.set_visible(False)
cb.ax.yaxis.set_major_formatter(COMA)
cb.set_label("rareza = distancia coseno media a 7 vecinos", color=DIM)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "tsne_rareza.png")

# ---------------------------------------------------------------- 5. matriz de confusión del kNN
order_cls = [8, 9, 4, 2, 3, 1, 5, 6, 7, 0]   # agrupadas por familia: canto, lisas, fusiones, espirales
cm = confusion_matrix(labels, cnx_pred, labels=range(10), normalize="true")[np.ix_(order_cls, order_cls)]
cm_cmap = LinearSegmentedColormap.from_list("cm", ["#000000", "#3b2e1c", ACCENT, "#fff1d0"])
fig, ax = plt.subplots(figsize=(9.4, 8.2))
ax.imshow(cm, cmap=cm_cmap, vmin=0, vmax=0.9)
for i in range(10):
    for j in range(10):
        v = cm[i, j]
        if v >= 0.05:
            ax.text(j, i, es(v).lstrip("0"), ha="center", va="center", fontsize=10,
                    color="#000000" if v > 0.45 else FG)
names = [SHORT[c] for c in order_cls]
ax.set_xticks(range(10), names, rotation=40, ha="right", fontsize=10)
ax.set_yticks(range(10), names, fontsize=10)
ax.set_xlabel("predicción del kNN", labelpad=8)
ax.set_ylabel("clase real (Galaxy Zoo)", labelpad=8)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "confusion_knn.png")

# ---------------------------------------------------------------- 6. la más rara y el top 8
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, im, t in zip(axes, [images[3565], seg[3565]], ["original", "segmentada (lo que ve el modelo)"]):
    ax.imshow(crop(im, 140))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(t, fontsize=11, color=DIM, loc="left")
    for s in ax.spines.values():
        s.set_color(FAINT)
fig.subplots_adjust(wspace=0.05)
save(fig, "rara_3565.png")

fig, axes = plt.subplots(1, 8, figsize=(19, 3.2))
for ax, g in zip(axes, rarest[:8]):
    ax.imshow(crop(images[g], 130))
    ax.set_xticks([]); ax.set_yticks([])
    hit = clip_pred[g] == labels[g]
    for s in ax.spines.values():
        s.set_color(ACCENT if g == 3565 else FAINT)
        s.set_linewidth(2 if g == 3565 else 1)
    ax.set_title(f"#{g}  {es(rareza[g], 3)}", fontsize=10, color=ACCENT if g == 3565 else FG, loc="left")
    ax.set_xlabel(f"{SHORT[labels[g]]}\n→ {SHORT[clip_pred[g]]}", fontsize=9, color=GOOD if hit else BAD)
fig.subplots_adjust(wspace=0.06)
save(fig, "top8_raras.png")

# ---------------------------------------------------------------- 7. fallos del zero-shot de CLIP (apartado B, V1)
fallos = [(4661, "Edge-on con bulbo"), (840, "Merging"), (3631, "Loose Spiral"),
          (4387, "Edge-on sin bulbo"), (4379, "Edge-on sin bulbo")]
fig, axes = plt.subplots(1, 5, figsize=(16, 3.9))
for ax, (g, real) in zip(axes, fallos):
    assert SHORT[labels[g]] == real
    ax.imshow(crop(images[g], 200))
    ins = ax.inset_axes([0.64, 0.64, 0.35, 0.35])
    ins.imshow(crop(seg[g], 200)); ins.set_xticks([]); ins.set_yticks([])
    for s in ins.spines.values():
        s.set_color(DIM)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(FAINT)
    ax.set_title(f"#{g}", fontsize=11, color=FG, loc="left")
    ax.set_xlabel(f"{real}\n→ Cigar  p≈1,00", fontsize=10, color=BAD)
fig.subplots_adjust(wspace=0.06)
save(fig, "fallos_clip.png")

# ---------------------------------------------------------------- 8. Wooclap: ¿qué galaxia es?
quiz = [4002, 3629, 679, 3565]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
for ax, g, letra in zip(axes, quiz, "ABCD"):
    ax.imshow(crop(images[g], 150))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(FAINT)
    ax.set_title(letra, fontsize=18, color=ACCENT, loc="left")
fig.subplots_adjust(wspace=0.06)
save(fig, "wooclap.png")
for g in quiz:
    print(f"    quiz #{g}: real={SHORT[labels[g]]}  kNN ConvNeXt={SHORT[cnx_pred[g]]}  kNN CLIP={SHORT[clip_pred[g]]}")

# ---------------------------------------------------------------- 9. pregunta extra de Wooclap: #2880 y sus 7 vecinas
# Espiral barrada con otra galaxia pegada: parece una fusión y el kNN la llama Merging
WOOCLAP = 2880
q = WOOCLAP
fig, axes = plt.subplots(1, 8, figsize=(19, 3.3), gridspec_kw={"width_ratios": [1.25] + [1] * 7})
axes[0].imshow(crop(images[q], 140))
axes[0].set_title(f"consulta #{q}", fontsize=10, color=ACCENT, loc="left")
axes[0].set_xlabel(f"real: {SHORT[labels[q]]}\nkNN: {SHORT[cnx_pred[q]]}", fontsize=9, color=BAD)
for ax, n, s in zip(axes[1:], cnx_nbrs[q], cnx_sims[q]):
    ax.imshow(crop(images[n], 140))
    same = labels[n] == labels[q]
    ax.set_title(f"sim {es(s)}", fontsize=9, color=DIM, loc="left")
    ax.set_xlabel(SHORT[labels[n]], fontsize=9, color=GOOD if same else BAD)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(FAINT)
fig.subplots_adjust(wspace=0.06)
save(fig, f"vecinas_{WOOCLAP}.png")

# ---------------------------------------------------------------- 10. rareza frente a acierto (quintiles)
import pandas as pd
quint = pd.qcut(rareza, 5, labels=False)
acc_q = [(clip_pred[quint == q] == labels[quint == q]).mean() for q in range(5)]
print("    acierto por quintil de rareza:", np.round(acc_q, 3))

# ---------------------------------------------------------------- 11. portada y pregunta de Wooclap
for name, g, size in [("portada.png", np.where(labels == 6)[0][0], 200), (f"wooclap_{WOOCLAP}.png", WOOCLAP, 150)]:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(crop(images[g], size))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, name)

# ---------------------------------------------------------------- 12. elección de k (kNN sobre CLIP)
K_VALUES = [1, 3, 5, 7, 10, 15, 20, 30]
Xc = prepare_knn(clip)
idx_c = faiss.IndexFlatIP(Xc.shape[1]); idx_c.add(Xc)
s30, n30 = idx_c.search(Xc, 30 + knn_extra)
valid = (n30 >= 0) & (source[n30] != source[:, None])
first = np.argsort(~valid, axis=1, kind="stable")[:, :30]
n30, s30 = np.take_along_axis(n30, first, 1), np.take_along_axis(s30, first, 1)
accs, f1s = [], []
for k in K_VALUES:
    votes = np.zeros((len(n30), n_classes))
    np.add.at(votes, (np.arange(len(n30))[:, None], labels[n30[:, :k]]), s30[:, :k])
    p = votes.argmax(1)
    accs.append(accuracy_score(labels, p)); f1s.append(f1_score(labels, p, average="macro"))
assert round(f1s[3], 3) == 0.570
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(K_VALUES, accs, "-o", color=FG, ms=4, lw=1.2, label="accuracy")
ax.plot(K_VALUES, f1s, "-o", color=ACCENT, ms=4, lw=1.2, label="F1 macro")
ax.axvline(7, color=DIM, ls=":", lw=1)
ax.text(7.6, 0.515, "k = 7", color=ACCENT, fontsize=11)
ax.set_xticks(K_VALUES); ax.set_xlabel("k vecinos"); ax.set_ylim(0.49, 0.61)
ax.yaxis.set_major_formatter(COMA)
ax.legend(frameon=False, labelcolor=FG, loc="lower right")
save(fig, "k_codo.png")

# ---------------------------------------------------------------- 13. colapso del zero-shot (recuentos del cuaderno, apartado B)
pred_counts = {   # nº de galaxias predichas en cada clase (de 5.000; 500 reales por clase)
    "V1 · nombre":      [0, 48, 938, 225, 3787, 2, 0, 0, 0, 0],
    "V2 · plantilla":   [1371, 11, 2, 1072, 2419, 2, 0, 0, 123, 0],
    "V3 · descripción": [5, 3, 88, 4705, 194, 4, 0, 0, 1, 0],
    "V4 · astronómico": [2799, 49, 1, 112, 1955, 0, 1, 0, 80, 3],
    "V5 · ensemble":    [5, 14, 0, 3760, 1210, 1, 0, 0, 10, 0],
    "real":             [500] * 10,
}
fig, ax = plt.subplots(figsize=(12, 4.2))
for row, (name, counts) in enumerate(list(pred_counts.items())[::-1]):
    left = 0
    for c, v in enumerate(counts):
        ax.barh(row, v, left=left, color=CLASS_COLORS[c], height=0.62, edgecolor=BG, linewidth=0.6)
        if v >= 600:
            ax.text(left + v / 2, row, SHORT[c], ha="center", va="center", fontsize=9, color="#000000")
        left += v
ax.set_yticks(range(len(pred_counts)), list(pred_counts)[::-1], fontsize=11)
ax.set_xlim(0, 5000); ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
ax.set_xlabel("galaxias asignadas a cada clase (de 5.000)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(fig, "colapso_clip.png")

# ---------------------------------------------------------------- 14. Hu: contorno central sobre la imagen segmentada
import cv2
from skimage.feature import hog


def hu_contour(img, umbral_v=60):
    """Mismo preprocesado que hu_steps() del cuaderno; devuelve el contorno central y los 7 Hu (log)."""
    suav = cv2.GaussianBlur(img, (11, 11), 3)
    s = img.copy()
    s[cv2.cvtColor(suav, cv2.COLOR_RGB2HSV)[:, :, 2] < umbral_v] = 0
    gray = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c0 = np.array(gray.shape[::-1]) // 2
    best = min(cnts, key=lambda c: np.sum((c.reshape(-1, 2).mean(0) - c0) ** 2))
    hu = cv2.HuMoments(cv2.moments(best)).flatten()
    return best, -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)


hu_examples = [np.where(labels == 2)[0][0], 4002, 868]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
for ax, g in zip(axes, hu_examples):
    cnt, hu = hu_contour(seg[g])
    ax.imshow(seg[g])
    pts = cnt.reshape(-1, 2)
    ax.plot(*np.vstack([pts, pts[:1]]).T, color=ACCENT, lw=1.6)
    cx, cy = pts.mean(0)
    ax.set_xlim(cx - 70, cx + 70); ax.set_ylim(cy + 70, cy - 70)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(FAINT)
    ax.set_title(SHORT[labels[g]], fontsize=12, color=FG, loc="left")
    ax.set_xlabel(f"φ1 = {es(hu[0])}   φ2 = {es(hu[1])}", fontsize=11, color=DIM)
fig.subplots_adjust(wspace=0.06)
save(fig, "hu_contornos.png")

# ---------------------------------------------------------------- 15. base de Zernike (n ≤ 4)
coords = (np.arange(64) - 31.5) / 32
xx, yy = np.meshgrid(coords, coords)
rho, theta = np.hypot(xx, yy), np.arctan2(yy, xx)
from math import factorial


def radial(n, m, r):
    return sum((-1) ** s * factorial(n - s) / (factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s))
               * r ** (n - 2 * s) for s in range((n - m) // 2 + 1))


zern_cmap = LinearSegmentedColormap.from_list("zern", ["#6f8fdc", "#000000", ACCENT])
nm = [(n, m) for n in range(5) for m in range(n % 2, n + 1, 2)]
fig, axes = plt.subplots(1, len(nm), figsize=(2 * len(nm), 2.5))
for ax, (n, m) in zip(axes, nm):
    V = radial(n, m, rho) * np.cos(m * theta)
    V[rho > 1] = np.nan
    ax.imshow(V, cmap=zern_cmap, vmin=-1, vmax=1)
    ax.set_title(f"n={n} m={m}", fontsize=10, color=DIM)
    ax.axis("off")
fig.subplots_adjust(wspace=0.08)
save(fig, "zernike_base.png")

# ---------------------------------------------------------------- 16. HOG visualizado
hog_examples = [np.where(labels == 6)[0][0], 4002, 868]
fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
for j, g in enumerate(hog_examples):
    gray = (seg[g].astype(np.float32) / 255) @ np.array([0.2125, 0.7154, 0.0721], dtype=np.float32)
    gray = gray.reshape(128, 2, 128, 2).mean(axis=(1, 3))              # 256 → 128, como en el cuaderno
    _, vis = hog(gray, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2), visualize=True)
    axes[0, j].imshow(crop(images[g], 200))
    axes[1, j].imshow(vis[14:114, 14:114], cmap=LinearSegmentedColormap.from_list("h", ["#000", ACCENT, "#fff1d0"]))
    axes[0, j].set_title(SHORT[labels[g]], fontsize=12, color=FG, loc="left")
    for ax in axes[:, j]:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(FAINT)
fig.subplots_adjust(wspace=0.05, hspace=0.12)
save(fig, "hog_vis.png")

# ---------------------------------------------------------------- 17. t-SNE: clásicos frente a red
FAM_COLOR = {c: col for _, cls, col in FAMILIAS for c in cls}
paneles = [("Momentos de Hu", "hu"), ("Momentos de Zernike", "zernike"), ("ConvNeXt-Tiny", "convnext_last")]
fig, axes = plt.subplots(1, 3, figsize=(18, 6.2))
for ax, (titulo, key) in zip(axes, paneles):
    t = np.load(glob.glob(f"data/cache/tsne2d_{key}_{FP}_*.npy")[0])
    ax.scatter(*t.T, s=3, c=[FAM_COLOR[c] for c in tl], alpha=0.8, linewidths=0)
    ax.set_title(titulo, fontsize=14, color=FG, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.subplots_adjust(wspace=0.08)
save(fig, "tsne_comparada.png")

# ---------------------------------------------------------------- 18. t-SNE individuales (Hu, HOG) y Zernike frente a ConvNeXt
# 10 tonos bien separados sobre negro, agrupados por familia (fusión rojos, lisas amarillos/verdes,
# espirales azules/violeta, de canto rosa/blanco)
TSNE10 = ["#e5707a", "#ff9f43", "#f6e05e", "#b5d96b", "#4fd1a5",
          "#4fc3f7", "#5b7cfa", "#b388ff", "#f78fd0", "#e9e6df"]


def tsne_family(ax, key, por_clase=False):
    t = np.load(glob.glob(f"data/cache/tsne2d_{key}_{FP}_*.npy")[0])
    cols = [TSNE10[c] for c in tl] if por_clase else [FAM_COLOR[c] for c in tl]
    ax.scatter(*t.T, s=4, c=cols, alpha=0.8, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


for key, name in [("hu", "tsne_hu.png"), ("hog", "tsne_hog.png")]:
    fig, ax = plt.subplots(figsize=(7, 7))
    tsne_family(ax, key, por_clase=True)
    save(fig, name)

fig, axes = plt.subplots(1, 2, figsize=(16, 7.4))
for ax, (titulo, key) in zip(axes, [("Zernike · mejor clásico", "zernike"), ("ConvNeXt-Tiny · mejor red", "convnext_last")]):
    tsne_family(ax, key)
    ax.set_title(titulo, fontsize=15, color=FG, loc="left")
fig.subplots_adjust(wspace=0.08)
save(fig, "tsne_zernike_convnext.png")

# ---------------------------------------------------------------- 19. rareza por clase y vecinas de la más rara
rar_cls = np.array([rareza[labels == c].mean() for c in range(n_classes)])
acc_cls = np.array([(clip_pred[labels == c] == c).mean() for c in range(n_classes)])
assert round(rar_cls[1], 3) == 0.374 and round(rar_cls[2], 3) == 0.208, "no coincide con el cuaderno"
orden_cls = np.argsort(rar_cls)            # la más rara arriba
fig, ax = plt.subplots(figsize=(9, 6.2))
ax.barh(range(n_classes), rar_cls[orden_cls], height=0.62,
        color=[ACCENT if c == orden_cls[-1] else "#5a5248" for c in orden_cls])
for row, c in enumerate(orden_cls):
    ax.text(rar_cls[c] + 0.004, row, es(rar_cls[c], 3), va="center", fontsize=12,
            color=ACCENT if c == orden_cls[-1] else FG)
    ax.text(0.50, row, f"{acc_cls[c] * 100:.0f} %", va="center", ha="right", fontsize=12,
            color=BAD if acc_cls[c] < 0.45 else FG)
ax.text(0.50, n_classes - 0.35, "acierto kNN", ha="right", fontsize=10, color=DIM)
ax.text(0.0, n_classes - 0.35, "rareza media", ha="left", fontsize=10, color=DIM)
ax.set_yticks(range(n_classes), [SHORT[c] for c in orden_cls], fontsize=12, color=FG)
ax.set_xlim(0, 0.50)
ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
ax.xaxis.set_major_formatter(COMA)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("distancia coseno media a 7 vecinas · CLIP", color=DIM)
ax.spines["left"].set_visible(False); ax.spines["bottom"].set_bounds(0, 0.4)
save(fig, "rareza_clase.png")
print("    rareza media por clase:", {SHORT[c]: round(float(rar_cls[c]), 3) for c in orden_cls[::-1]})
print("    acierto kNN CLIP por clase:", {SHORT[c]: round(float(acc_cls[c]), 3) for c in orden_cls[::-1]})
print("    quintiles de rareza (límites):", np.round(np.quantile(rareza, [0, .2, .4, .6, .8, 1]), 3))

q = 3565
fig, axes = plt.subplots(1, 8, figsize=(19, 3.4), gridspec_kw={"width_ratios": [1.25] + [1] * 7})
axes[0].imshow(crop(images[q], 140))
axes[0].set_title(f"#{q} · rareza {es(rareza[q], 3)}", fontsize=10, color=ACCENT, loc="left")
axes[0].set_xlabel(f"real: {SHORT[labels[q]]}\nkNN: {SHORT[clip_pred[q]]}", fontsize=9, color=BAD)
for ax, n, s in zip(axes[1:], clip_nbrs[q], clip_sims[q]):
    ax.imshow(crop(images[n], 140))
    ax.set_title(f"#{n} · sim {es(s)}", fontsize=9, color=DIM, loc="left")
    ax.set_xlabel(SHORT[labels[n]], fontsize=9, color=GOOD if labels[n] == labels[q] else BAD)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(FAINT)
axes[0].spines[:].set_color(ACCENT)
fig.subplots_adjust(wspace=0.06)
save(fig, "vecinas_3565.png")
print("    vecinas de #3565:", [(int(n), SHORT[labels[n]], round(float(s), 3)) for n, s in zip(clip_nbrs[q], clip_sims[q])])
