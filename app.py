# -*- coding: utf-8 -*-
"""
Aplicación Streamlit - PC3 Ciencia de Datos I (UNALM)
Clasificación de frutas comercializadas en el Perú.

Carga el modelo y el preprocesamiento guardados por el notebook (no reentrena).
Archivos necesarios en la misma carpeta que app.py:
    config.json, caracteristicas.py, requirements.txt y
    modelo_cnn.keras  o  modelo_tradicional.joblib (según el modelo final)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import joblib
import streamlit as st
from streamlit_option_menu import option_menu

import caracteristicas as C   # mismo preprocesamiento que en el notebook

CARPETA = Path(__file__).parent

st.set_page_config(page_title="Clasificador de frutas peruanas", page_icon="🍊", layout="centered")


# ------------------------------------------------------------------------------
# Carga del modelo (una sola vez gracias a la caché)
# ------------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    with open(CARPETA / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    if config["modelo_final"] == "cnn":
        import tensorflow as tf
        modelo = tf.keras.models.load_model(CARPETA / "modelo_cnn.keras")
    else:
        modelo = joblib.load(CARPETA / "modelo_tradicional.joblib")
    return config, modelo


def predecir(img256, config, modelo):
    """img256: imagen RGB uint8 de 256x256 (salida de C.leer_imagen)."""
    if config["modelo_final"] == "cnn":
        t = config["tam_cnn"]
        x = cv2.resize(img256, (t, t), interpolation=cv2.INTER_AREA).astype("float32")[None] / 255.0
        return modelo.predict(x, verbose=0)[0]
    return modelo.predict_proba(img256[None])[0]


def grafico_probabilidades(prob, clases):
    k = int(np.argmax(prob))
    colores = ["skyblue"] * len(clases)
    colores[k] = "red"
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(clases) + 1))
    barras = ax.barh(np.arange(len(clases)), prob, color=colores)
    ax.set_yticks(np.arange(len(clases)))
    ax.set_yticklabels([c.capitalize() for c in clases])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Probabilidad")
    ax.set_title("Probabilidad de cada clase")
    for b, p in zip(barras, prob):
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{p * 100:.1f}%", va="center")
    plt.tight_layout()
    return fig


try:
    CONFIG, MODELO = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

CLASES = CONFIG["clases"]

# ------------------------------------------------------------------------------
# Menú lateral (como en el ejemplo del curso)
# ------------------------------------------------------------------------------
with st.sidebar:
    seleccion = option_menu(
        menu_title="Clasificador de frutas",
        options=["Predecir", "Acerca del proyecto"],
        icons=["camera", "info-circle"],
        menu_icon="basket",
        default_index=0,
    )

# ------------------------------------------------------------------------------
if seleccion == "Predecir":
    st.title("🍊 Clasificación de frutas peruanas")
    st.write("Suba una fotografía de una fruta y el modelo indicará a qué categoría pertenece, "
             "junto con la probabilidad estimada para cada clase.")
    st.caption("Categorías: " + ", ".join(c.capitalize() for c in CLASES))

    archivo = st.file_uploader("Cargar fotografía", type=["jpg", "jpeg", "png", "webp", "bmp"])

    if archivo is not None:
        try:
            img = C.leer_imagen(archivo)        # corrige orientación, RGB y 256x256
        except Exception as e:
            st.error(f"No se pudo leer la imagen: {e}")
            st.stop()

        archivo.seek(0)
        st.image(archivo, caption="Imagen cargada", width=380)

        with st.spinner("Clasificando..."):
            prob = predecir(img, CONFIG, MODELO)

        k = int(np.argmax(prob))
        st.subheader(f"Predicción: **{CLASES[k].capitalize()}**")
        st.metric("Confianza", f"{prob[k] * 100:.1f} %")
        if prob[k] < 0.5:
            st.warning("La confianza es baja: la foto podría no corresponder a ninguna de las categorías "
                       "entrenadas o tener un fondo o iluminación muy distintos.")

        st.pyplot(grafico_probabilidades(prob, CLASES))
        tabla = pd.DataFrame({"Clase": [c.capitalize() for c in CLASES],
                              "Probabilidad (%)": np.round(prob * 100, 2)})
        st.dataframe(tabla.sort_values("Probabilidad (%)", ascending=False),
                     hide_index=True)

# ------------------------------------------------------------------------------
elif seleccion == "Acerca del proyecto":
    st.title("Acerca del proyecto")
    st.markdown(
        """
**Práctica Calificada 3 — Ciencia de Datos I, Universidad Nacional Agraria La Molina**

Sistema de clasificación de imágenes de frutas comercializadas en el Perú. El dataset fue
recolectado por el equipo con fotografías propias (distintos fondos, ángulos, distancias e
iluminación).

**Metodología**
1. Exploración, limpieza (duplicados) y partición por fruta física para evitar fuga de datos.
2. Representaciones visuales: histogramas RGB, HOG, LBP, GLCM, SIFT-BoVW y combinada.
3. Modelos tradicionales (Regresión Logística, KNN, Random Forest) con validación cruzada de
   5 folds y GridSearchCV.
4. Red neuronal convolucional entrenada desde cero con aumentación de datos.
5. Elección del modelo final por **F1 macro** en un conjunto de prueba independiente.
"""
    )
    if CONFIG["modelo_final"] == "cnn":
        st.info("Modelo en uso: **Red neuronal convolucional (CNN)**")
    else:
        st.info(f"Modelo en uso: **{CONFIG['algoritmo_tradicional']} + "
                f"{CONFIG['representacion_tradicional']}**")

    met = pd.DataFrame(CONFIG.get("metricas_prueba", {})).T
    if not met.empty:
        st.write("**Métricas en el conjunto de prueba**")
        st.dataframe(met.round(3))
    st.write("**Clases:** " + ", ".join(c.capitalize() for c in CLASES))
