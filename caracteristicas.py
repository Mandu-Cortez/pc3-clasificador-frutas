# -*- coding: utf-8 -*-
"""
caracteristicas.py
==================
Módulo compartido por el notebook de Colab y la aplicación Streamlit.

Contiene:
  * leer_imagen(): lectura y redimensionamiento idéntico en entrenamiento e inferencia.
  * Funciones de extracción de características: histogramas RGB, HOG, LBP, GLCM,
    descriptores SIFT (rellenados con NaN) y píxeles RGB.
  * ExtractorCaracteristicas: transformador sin parámetros aprendidos (stateless)
    que convierte imágenes en el vector de una representación.
  * BolsaPalabrasVisuales: transformador SIFT-BoVW cuyo vocabulario (k-means) se
    aprende SOLO con los datos que recibe en fit(); dentro de un Pipeline y de
    validación cruzada se recalcula en cada fold (sin fuga de datos).

Es importante que el notebook y la app usen ESTE MISMO archivo: joblib guarda las
clases por su nombre de módulo, por eso la app debe tener caracteristicas.py junto
a app.py.
"""
import numpy as np
import cv2
from PIL import Image, ImageOps
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans

# ---------------------------------------------------------------------------
# Parámetros globales (se documentan en el informe)
# ---------------------------------------------------------------------------
TAM_BASE = 256          # todas las fotos se llevan a 256 x 256 al leerlas
TAM_DESCRIPTORES = 128  # HOG, LBP, GLCM e histogramas trabajan a 128 x 128
TAM_PIXELES = 32        # representación de píxeles directos: 32 x 32 x 3 = 3072

BINS_RGB = 16                                   # 16 x 3 = 48 características
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2-Hys")  # 7x7x2x2x9 = 1764
LBP_P, LBP_R = 8, 1                             # 'nri_uniform' -> 59 patrones
GLCM_NIVELES = 32
GLCM_DISTANCIAS = [1]
GLCM_ANGULOS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]           # 0°, 45°, 90°, 135°
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]  # 5 x 4 = 20
SIFT_MAX_PUNTOS = 100   # máximo de puntos clave por imagen
SIFT_DIM = 128          # cada descriptor SIFT tiene 128 componentes

# Bloques de características que componen cada representación.
# En 'COMBINADO_SIFT' el bloque 'sift' debe ir AL FINAL (ver construir pipeline en el notebook).
REPRESENTACIONES = {
    "RGB": ["hist_rgb"],
    "HOG": ["hog"],
    "LBP": ["lbp"],
    "GLCM": ["glcm"],
    "COMBINADO": ["hist_rgb", "hog", "lbp", "glcm"],
    "SIFT_BoVW": ["sift"],
    "COMBINADO_SIFT": ["hist_rgb", "hog", "lbp", "glcm", "sift"],
    "PIXELES_RGB": ["pixeles"],          # experimento adicional
}


# ---------------------------------------------------------------------------
# Lectura de imágenes
# ---------------------------------------------------------------------------
def leer_imagen(origen, tam=TAM_BASE):
    """Lee una imagen (ruta o archivo subido), corrige la orientación EXIF del
    celular, la convierte a RGB y la redimensiona a tam x tam (uint8)."""
    img = Image.open(origen)
    img = ImageOps.exif_transpose(img)   # fotos de celular giradas
    img = img.convert("RGB")
    arr = np.asarray(img)
    return cv2.resize(arr, (tam, tam), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Descriptores individuales (img: RGB uint8 de TAM_BASE x TAM_BASE)
# ---------------------------------------------------------------------------
def _reducir(img, tam):
    return cv2.resize(img, (tam, tam), interpolation=cv2.INTER_AREA)


def desc_pixeles(img):
    """Píxeles RGB aplanados (32x32x3 = 3072) normalizados a [0, 1]."""
    return (_reducir(img, TAM_PIXELES).astype(np.float32) / 255.0).ravel()


def desc_hist_rgb(img):
    """Histograma de 16 intervalos por canal R, G, B (normalizado): 48 valores."""
    im = _reducir(img, TAM_DESCRIPTORES)
    h = []
    for c in range(3):
        hc, _ = np.histogram(im[:, :, c], bins=BINS_RGB, range=(0, 256))
        h.append(hc / hc.sum())
    return np.concatenate(h).astype(np.float32)


def desc_hog(img):
    """HOG sobre la imagen RGB de 128x128 (skimage usa el canal de mayor gradiente):
    9 orientaciones, celdas de 16x16, bloques de 2x2 -> 1764 valores."""
    im = _reducir(img, TAM_DESCRIPTORES)
    return hog(im, channel_axis=-1, feature_vector=True, **HOG_PARAMS).astype(np.float32)


def _gris(img):
    return cv2.cvtColor(_reducir(img, TAM_DESCRIPTORES), cv2.COLOR_RGB2GRAY)


def desc_lbp(img):
    """Histograma LBP (P=8, R=1, 'nri_uniform'): 59 patrones, normalizado."""
    codigos = local_binary_pattern(_gris(img), P=LBP_P, R=LBP_R, method="nri_uniform")
    n_bins = LBP_P * (LBP_P - 1) + 3          # 59
    h, _ = np.histogram(codigos, bins=n_bins, range=(0, n_bins))
    return (h / h.sum()).astype(np.float32)


def desc_glcm(img):
    """GLCM en gris cuantizado a 32 niveles, d=1, ángulos 0/45/90/135:
    5 propiedades x 4 ángulos = 20 valores."""
    g = (_gris(img).astype(np.int32) * GLCM_NIVELES // 256).astype(np.uint8)
    m = graycomatrix(g, distances=GLCM_DISTANCIAS, angles=GLCM_ANGULOS,
                     levels=GLCM_NIVELES, symmetric=True, normed=True)
    v = np.concatenate([graycoprops(m, p).ravel() for p in GLCM_PROPS])
    return np.nan_to_num(v).astype(np.float32)


_SIFT = None


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=SIFT_MAX_PUNTOS)
    return _SIFT


def desc_sift(img):
    """Descriptores SIFT (hasta 100 puntos x 128) en escala de grises de 256x256.
    Se devuelven en un vector de longitud fija 100*128 rellenado con NaN para que
    el vocabulario BoVW pueda aprenderse DENTRO de cada fold."""
    gris = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, d = _sift().detectAndCompute(gris, None)
    salida = np.full((SIFT_MAX_PUNTOS, SIFT_DIM), np.nan, dtype=np.float32)
    if d is not None and len(d) > 0:
        d = d[:SIFT_MAX_PUNTOS]
        salida[: len(d)] = d
    return salida.ravel()


FUNCIONES = {
    "pixeles": desc_pixeles,
    "hist_rgb": desc_hist_rgb,
    "hog": desc_hog,
    "lbp": desc_lbp,
    "glcm": desc_glcm,
    "sift": desc_sift,
}


def extraer_bloques(imagenes, bloques=tuple(FUNCIONES)):
    """Calcula los bloques pedidos para una lista/arreglo de imágenes.
    Devuelve un diccionario {bloque: matriz (n_imagenes x dimension)}."""
    salida = {b: [] for b in bloques}
    for img in imagenes:
        for b in bloques:
            salida[b].append(FUNCIONES[b](img))
    return {b: np.vstack(v) for b, v in salida.items()}


def armar_representacion(bloques_dict, representacion):
    """Concatena los bloques que forman una representación."""
    return np.hstack([bloques_dict[b] for b in REPRESENTACIONES[representacion]])


def dimension_fija(representacion):
    """Número de columnas que NO son SIFT (las que van antes del bloque 'sift')."""
    dims = {"pixeles": TAM_PIXELES * TAM_PIXELES * 3, "hist_rgb": BINS_RGB * 3,
            "hog": 1764, "lbp": LBP_P * (LBP_P - 1) + 3,
            "glcm": len(GLCM_PROPS) * len(GLCM_ANGULOS) * len(GLCM_DISTANCIAS)}
    return sum(dims[b] for b in REPRESENTACIONES[representacion] if b != "sift")


# ---------------------------------------------------------------------------
# Transformadores para Pipeline de scikit-learn
# ---------------------------------------------------------------------------
class ExtractorCaracteristicas(BaseEstimator, TransformerMixin):
    """Convierte imágenes RGB (n, 256, 256, 3) en la matriz de una representación.
    No aprende nada de los datos (stateless), por eso no genera fuga de información.
    Se usa como primer paso del pipeline final que carga la app Streamlit."""

    def __init__(self, representacion="COMBINADO_SIFT"):
        self.representacion = representacion

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        bloques = extraer_bloques(X, REPRESENTACIONES[self.representacion])
        return armar_representacion(bloques, self.representacion)


class BolsaPalabrasVisuales(BaseEstimator, TransformerMixin):
    """SIFT + Bag of Visual Words.
    fit(): junta los descriptores SIFT de las imágenes de ENTRENAMIENTO recibidas
           y aprende un vocabulario de k palabras visuales con k-means.
    transform(): asigna cada descriptor a su palabra más cercana y devuelve el
           histograma normalizado de palabras (k valores por imagen)."""

    def __init__(self, k=50, max_descriptores=30000, random_state=42):
        self.k = k
        self.max_descriptores = max_descriptores
        self.random_state = random_state

    @staticmethod
    def _descriptores(fila):
        d = np.asarray(fila, dtype=np.float32).reshape(-1, SIFT_DIM)
        return d[~np.isnan(d).any(axis=1)]

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        todos = [self._descriptores(f) for f in X]
        todos = np.vstack([d for d in todos if len(d)]) if any(len(d) for d in todos) \
            else np.zeros((self.k, SIFT_DIM), np.float32)
        rng = np.random.RandomState(self.random_state)
        if len(todos) > self.max_descriptores:
            todos = todos[rng.choice(len(todos), self.max_descriptores, replace=False)]
        self.kmeans_ = MiniBatchKMeans(n_clusters=self.k, n_init=3, batch_size=2048,
                                       random_state=self.random_state).fit(todos)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        H = np.zeros((len(X), self.k), dtype=np.float32)
        for i, f in enumerate(X):
            d = self._descriptores(f)
            if len(d):
                palabras = self.kmeans_.predict(d)
                h = np.bincount(palabras, minlength=self.k).astype(np.float32)
                H[i] = h / h.sum()
        return H
