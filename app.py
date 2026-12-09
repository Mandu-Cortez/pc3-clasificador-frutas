# -*- coding: utf-8 -*-
"""
Aplicación Streamlit - PC3 Ciencia de Datos I (UNALM)
Clasificación de frutas comercializadas en el Perú.

Carga el modelo y el preprocesamiento guardados por el notebook (no reentrena).
Archivos necesarios en la misma carpeta que app.py:
    config.json, caracteristicas.py, requirements.txt y
    modelo_cnn.keras  o  modelo_tradicional.joblib (según el modelo final)
Opcional (tema claro): .streamlit/config.toml
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import joblib
import streamlit as st
from streamlit_option_menu import option_menu

import caracteristicas as C   # mismo preprocesamiento que en el notebook

CARPETA = Path(__file__).parent

st.set_page_config(page_title="Clasificador de frutas peruanas", page_icon="🍊", layout="wide")

# ------------------------------------------------------------------------------
# Estilo
# ------------------------------------------------------------------------------
VERDE, VERDE_OSC, NARANJA, CREMA = "#2E7D32", "#1F4D2B", "#E67E22", "#FAF8F2"
EMOJI = {"fresa": "🍓", "mango": "🥭", "manzana": "🍎", "naranja": "🍊", "pina": "🍍", "piña": "🍍",
         "platano": "🍌", "plátano": "🍌", "limon": "🍋", "limón": "🍋", "palta": "🥑", "uva": "🍇"}
NOMBRE = {"pina": "Piña", "platano": "Plátano", "limon": "Limón"}


def html(texto, donde=None):
    """Escribe HTML en una sola línea (evita que Markdown lo tome como bloque de código)."""
    limpio = " ".join(l.strip() for l in texto.splitlines() if l.strip())
    (donde or st).markdown(limpio, unsafe_allow_html=True)


def emoji(c):
    return EMOJI.get(c.lower(), "🍽️")


def nombre(c):
    return NOMBRE.get(c.lower(), c.capitalize())


html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
.stMarkdown p, .stMarkdown li, .card, .fila, .paso {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Poppins', sans-serif !important; color: {VERDE_OSC}; }}
.stApp {{ background: {CREMA}; color: #1F2A1F; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.6rem; max-width: 1150px; }}
section[data-testid="stSidebar"] {{ background: {VERDE_OSC}; }}
section[data-testid="stSidebar"] * {{ color: #F4F7F2; }}

.hero {{ background: linear-gradient(120deg, {VERDE_OSC} 0%, {VERDE} 55%, #6BA368 100%);
         border-radius: 22px; padding: 30px 36px; color: white; margin-bottom: 22px;
         box-shadow: 0 10px 30px rgba(31,77,43,.18); }}
.hero h1 {{ color: white !important; margin: 0 0 6px 0; font-size: 2.3rem; }}
.hero p {{ color: #E8F1E4; margin: 0; font-size: 1.05rem; }}
.chips {{ margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; }}
.chip {{ background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
         padding: 6px 14px; border-radius: 999px; font-size: .95rem; color: white; }}

.card {{ background: white; border-radius: 18px; padding: 22px 24px;
         box-shadow: 0 4px 18px rgba(31,77,43,.08); border: 1px solid #E5ECE1; }}
.res-emoji {{ font-size: 4.2rem; line-height: 1; }}
.res-label {{ color: #6B8F71; font-size: .9rem; text-transform: uppercase; letter-spacing: .12em; margin-top: 10px; }}
.res-nombre {{ font-family: 'Poppins', sans-serif; font-size: 2.4rem; font-weight: 700; color: {VERDE_OSC}; margin: 2px 0 6px 0; }}
.badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600; font-size: .9rem; }}
.alta {{ background: #E3F2E1; color: {VERDE}; }}
.media {{ background: #FFF1DE; color: #B85F0E; }}
.baja {{ background: #FDE5E2; color: #B23A2C; }}

.fila {{ display: flex; align-items: center; gap: 10px; margin: 10px 0; }}
.fila .et {{ width: 120px; font-weight: 500; }}
.barra {{ flex: 1; background: #EEF4EA; border-radius: 999px; height: 14px; overflow: hidden; }}
.relleno {{ height: 100%; border-radius: 999px; }}
.fila .pc {{ width: 62px; text-align: right; font-variant-numeric: tabular-nums; color: #44523F; }}

.kpi {{ background: white; border-radius: 16px; padding: 18px; text-align: center;
        border: 1px solid #E5ECE1; box-shadow: 0 3px 12px rgba(31,77,43,.06); }}
.kpi .v {{ font-family: 'Poppins', sans-serif; font-size: 2rem; font-weight: 700; color: {NARANJA}; }}
.kpi .l {{ color: #5B6B57; font-size: .9rem; }}
.paso {{ display: flex; gap: 14px; align-items: flex-start; margin: 12px 0; }}
.num {{ min-width: 34px; height: 34px; border-radius: 50%; background: {NARANJA}; color: white;
        display: flex; align-items: center; justify-content: center; font-weight: 700; }}
.pie {{ text-align: center; color: #7A8A75; font-size: .85rem; margin-top: 40px; }}

div[data-testid="stFileUploader"] section {{ background: white; border: 2px dashed #B9CDB2; border-radius: 16px; }}
div[data-testid="stImage"] img {{ border-radius: 16px; box-shadow: 0 4px 18px rgba(0,0,0,.10); }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
</style>
""")


# ------------------------------------------------------------------------------
# Modelo (se carga una sola vez gracias a la caché)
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


def barras_html(prob, clases):
    orden = np.argsort(-prob)
    filas = []
    for i, k in enumerate(orden):
        color = NARANJA if i == 0 else "#8DB58A"
        filas.append(
            f'<div class="fila"><div class="et">{emoji(clases[k])} {nombre(clases[k])}</div>'
            f'<div class="barra"><div class="relleno" style="width:{prob[k] * 100:.1f}%;background:{color}"></div></div>'
            f'<div class="pc">{prob[k] * 100:.1f}%</div></div>')
    return "".join(filas)


try:
    CONFIG, MODELO = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

CLASES = CONFIG["clases"]

# ------------------------------------------------------------------------------
# Menú lateral
# ------------------------------------------------------------------------------
with st.sidebar:
    html("<div style='text-align:center;font-size:3rem;margin-top:6px'>🍊🍓🥭</div>")
    seleccion = option_menu(
        menu_title="FrutIA Perú",
        options=["Clasificar", "Acerca del proyecto"],
        icons=["camera-fill", "info-circle-fill"],
        menu_icon="basket2-fill",
        default_index=0,
        styles={
            "container": {"padding": "6px", "background-color": VERDE_OSC},
            "menu-title": {"color": "white", "font-weight": "700", "font-size": "20px"},
            "menu-icon": {"color": "#F2C14E"},
            "icon": {"color": "#F2C14E", "font-size": "18px"},
            "nav-link": {"color": "white", "font-size": "15px", "border-radius": "12px",
                         "margin": "4px 0", "--hover-color": "#2E6B3D"},
            "nav-link-selected": {"background-color": NARANJA, "color": "white", "font-weight": "600"},
        },
    )
    html("""
    <div style='font-size:.85rem;opacity:.85;margin-top:18px;line-height:1.5'>
    <b>Universidad Nacional Agraria La Molina</b><br>Ciencia de Datos I · PC3
    </div>""")

# ------------------------------------------------------------------------------
if seleccion == "Clasificar":
    chips = "".join(f'<span class="chip">{emoji(c)} {nombre(c)}</span>' for c in CLASES)
    html(f"""
    <div class="hero">
      <h1>Clasificador de frutas peruanas</h1>
      <p>Sube o toma una foto de una fruta y la red neuronal te dirá cuál es, con su probabilidad.</p>
      <div class="chips">{chips}</div>
    </div>""")

    tab_subir, tab_camara = st.tabs(["📁  Subir foto", "📷  Tomar foto"])
    with tab_subir:
        archivo = st.file_uploader("Arrastra o elige una imagen", type=["jpg", "jpeg", "png", "webp", "bmp"])
    with tab_camara:
        foto = st.camera_input("Toma una foto de la fruta") if st.toggle("Activar cámara") else None
    entrada = foto if foto is not None else archivo

    if entrada is None:
        with st.expander("💡 Consejos para una buena foto"):
            st.markdown("- Una sola fruta, centrada y ocupando buena parte de la imagen.\n"
                        "- Buena iluminación, sin sombras fuertes.\n"
                        "- Fondo simple (mesa, plato o tela lisa).")
    else:
        try:
            img = C.leer_imagen(entrada)        # corrige orientación, RGB y 256x256
        except Exception as e:
            st.error(f"No se pudo leer la imagen: {e}")
            st.stop()

        with st.spinner("Analizando la imagen..."):
            prob = predecir(img, CONFIG, MODELO)
        k = int(np.argmax(prob))
        conf = float(prob[k])
        nivel, clase_css = ("Confianza alta", "alta") if conf >= 0.8 else \
                           ("Confianza media", "media") if conf >= 0.5 else ("Confianza baja", "baja")

        col_img, col_res = st.columns([1, 1.15], gap="large")
        with col_img:
            entrada.seek(0)
            original = C.ImageOps.exif_transpose(C.Image.open(entrada)).convert("RGB")
            original.thumbnail((900, 900))
            try:
                st.image(original, caption="Imagen analizada", width="stretch")
            except Exception:
                st.image(original, caption="Imagen analizada", use_container_width=True)
        with col_res:
            html(f"""
            <div class="card">
              <div class="res-emoji">{emoji(CLASES[k])}</div>
              <div class="res-label">Predicción</div>
              <div class="res-nombre">{nombre(CLASES[k])}</div>
              <span class="badge {clase_css}">{nivel} · {conf * 100:.1f}%</span>
              <div style="margin-top:20px;font-weight:600;color:{VERDE_OSC}">Probabilidad por clase</div>
              {barras_html(prob, CLASES)}
            </div>""")
            if conf < 0.5:
                st.warning("La confianza es baja: la foto podría no ser de ninguna de las frutas entrenadas "
                           "o tener un fondo o iluminación muy distintos.")

# ------------------------------------------------------------------------------
elif seleccion == "Acerca del proyecto":
    html("""
    <div class="hero">
      <h1>Acerca del proyecto</h1>
      <p>Práctica Calificada 3 · Ciencia de Datos I · Universidad Nacional Agraria La Molina</p>
    </div>""")

    if CONFIG["modelo_final"] == "cnn":
        modelo_txt = "Red neuronal convolucional (CNN) entrenada desde cero"
        met = CONFIG.get("metricas_prueba", {}).get("cnn", {})
    else:
        modelo_txt = f"{CONFIG['algoritmo_tradicional']} + {CONFIG['representacion_tradicional']}"
        met = CONFIG.get("metricas_prueba", {}).get("tradicional", {})

    st.markdown(f"#### Modelo en uso: {modelo_txt}")
    met = {k: v for k, v in met.items() if isinstance(v, (int, float))}
    if met:
        cols = st.columns(min(len(met), 4))
        for col, (k, v) in zip(cols, list(met.items())[:4]):
            valor = f"{v * 100:.1f}%" if 0 <= v <= 1 else f"{v:,.2f}"
            html(f'<div class="kpi"><div class="v">{valor}</div><div class="l">{k} (prueba)</div></div>', col)

    st.write("")
    izq, der = st.columns([1.3, 1], gap="large")
    with izq:
        st.markdown("#### ¿Cómo se construyó?")
        pasos = ["Recolección de fotos de 5 frutas, exploración y limpieza de duplicados.",
                 "Partición sin fuga de datos: entrenamiento, validación y prueba.",
                 "Descriptores visuales: color RGB, HOG, LBP, GLCM, SIFT-BoVW y combinado.",
                 "Regresión Logística, KNN y Random Forest con validación cruzada de 5 folds.",
                 "CNN desde cero con aumentación de datos; se eligió el mejor modelo por F1 macro."]
        html("".join(f'<div class="paso"><div class="num">{i}</div><div>{p}</div></div>'
                            for i, p in enumerate(pasos, 1)))
    with der:
        st.markdown("#### Equipo")
        html(f"""
        <div class="card">
          Arévalo Aquije, Eduardo Daniel<br>
          Mandujano Cortez, Anthony Luis<br>
          Postigo Tafur, Luis Sebastián<br>
          Sánchez Pacuri, Gerson Junior
          <hr style="border:none;border-top:1px solid #E5ECE1;margin:14px 0">
          <b style="color:{VERDE_OSC}">Docente:</b> Aldo Richard Meza Rodríguez
        </div>""")
        st.markdown("#### Clases")
        html('<div class="chips">' + "".join(
            f'<span class="chip" style="background:#EEF4EA;color:{VERDE_OSC};border-color:#D5E3CF">'
            f'{emoji(c)} {nombre(c)}</span>' for c in CLASES) + "</div>")

html('<div class="pie">PC3 · Ciencia de Datos I · UNALM · 2026</div>')
