"""Tienda demostrativa SYD con asistente de compra conectado a Flask."""
import base64
import json
import os
from html import escape
from io import BytesIO
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parent
API = os.environ.get("SYD_API", "http://127.0.0.1:8512")
st.set_page_config(page_title="SYD | Periféricos", layout="wide")
catalogo = json.loads((RAIZ / "catalogo.json").read_text(encoding="utf-8"))
productos = {p["id"]: p for p in catalogo}
categorias = {"Todos": None, "Monitores": "monitor", "Mouse": "mouse", "Teclados": "teclado"}
s = st.session_state
for clave, valor in {"historial": [], "carrito": {}, "sku": None, "producto": None}.items():
    s.setdefault(clave, valor)


def precio(importe):
    """Muestra precios de demostración en pesos mexicanos."""
    return f"${importe:,} MXN"


@st.cache_data(show_spinner=False)
def imagen(nombre, ancho):
    """Prepara con Pillow una fotografía local al tamaño de presentación."""
    with Image.open(RAIZ / "imagenes" / nombre) as original:
        foto = ImageOps.exif_transpose(original).convert("RGB")
        foto.thumbnail((ancho, ancho))
        salida = BytesIO()
        foto.save(salida, "WEBP", quality=87)
    return "data:image/webp;base64," + base64.b64encode(salida.getvalue()).decode("ascii")


def elegir(sku):
    """Vincula la consulta al artículo elegido y descarta el contexto visual anterior."""
    s.sku = sku
    s.producto = None


def agregar(sku):
    """Añade una unidad al carrito de la sesión."""
    s.carrito[sku] = s.carrito.get(sku, 0) + 1


@st.dialog("Ficha de producto")
def ficha(p):
    st.image(str(RAIZ / "imagenes" / p["imagen"]), width="stretch")
    st.subheader(p["nombre"])
    st.write(p["detalle"])
    st.write(precio(p["precio_mxn"]))
    if st.button("Añadir al carrito", key="agregar", type="primary"):
        agregar(p["id"])
        st.rerun()
    if st.button("Consultar con ChatSYD", key="desde_ficha"):
        elegir(p["id"])
        st.rerun()


@st.dialog("Tu carrito")
def mostrar_carrito():
    """Permite revisar cantidades y retirar artículos de la compra simulada."""
    if not s.carrito:
        st.write("Tu carrito está vacío.")
    for sku, cantidad in list(s.carrito.items()):
        p = productos[sku]
        st.write(f"{cantidad} × {p['nombre']} · {precio(cantidad * p['precio_mxn'])}")
        if st.button("Retirar una unidad", key="restar_" + sku):
            s.carrito[sku] -= 1
            if s.carrito[sku] == 0:
                del s.carrito[sku]
            st.rerun()
    total = sum(productos[k]["precio_mxn"] * n for k, n in s.carrito.items())
    st.write("Total: " + precio(total))
    st.caption("Carrito de demostración. No se procesan pedidos ni pagos.")


def enviar(texto, foto):
    """Consulta la API y combina su intención con la ficha seleccionada."""
    if foto is not None and foto.size > 5 * 1024 * 1024:
        st.error("Elige una imagen de hasta 5 MB.")
        return
    item = productos.get(s.sku)
    anterior = s.producto
    if item and texto.strip().casefold() != "resultado imagen":
        anterior = item["clase"]
    archivos = {"imagen": ("foto", foto.getvalue())} if foto is not None else None
    try:
        with st.spinner("Consultando…"):
            r = requests.post(API + "/consulta", data={"texto": texto, "producto": anterior or ""},
                              files=archivos, timeout=(3, 45))
        datos = r.json()
        if not r.ok:
            st.error(datos.get("error", "No se pudo completar la consulta."))
            return
        respuesta = datos["respuesta"]
        visual = datos["visual"]
        if visual:
            # Una foto identifica una categoría, nunca un SKU específico.
            s.sku = None
            s.producto = datos["producto"]
            respuesta += f"\nPredicción visual: {visual['clase']} ({visual['puntuacion']:.1%}, estimación del modelo)."
        elif item and datos["intencion"] == "precio":
            respuesta = f"{item['nombre']} figura en el catálogo de demostración a {precio(item['precio_mxn'])}."
        elif item and datos["intencion"] == "caracteristicas":
            respuesta = f"{item['nombre']}. {item['detalle']}"
        if datos["intencion"] == "salir":
            elegir(None)
        entrada = " · ".join(filter(None, [item["nombre"] if item and not visual else "",
                                           texto, "Foto adjunta" if foto is not None else ""]))
        s.historial.append((entrada, respuesta))
    except (requests.RequestException, ValueError, KeyError):
        st.error("No se pudo completar la consulta. Intenta nuevamente.")
        return
    st.rerun()


def asistente():
    """Mantiene la consulta y la foto junto al catálogo."""
    st.html('<div id="chat-syd" class="syd-titulo">ChatSYD</div><div class="syd-sub">Asistente de compra</div>')
    p = productos.get(s.sku)
    if p:
        st.html(f'<div class="syd-seleccion"><img alt="" src="{imagen(p["imagen"], 120)}">{escape(p["nombre"])}</div>')
    elif s.producto:
        st.caption("Último periférico identificado: " + s.producto)
    for pregunta, respuesta in s.historial:
        st.chat_message("user").text(pregunta)
        st.chat_message("assistant").text(respuesta)
    with st.form("consulta", clear_on_submit=True):
        texto = st.text_input("Tu pregunta", placeholder="¿Qué garantía tiene?", max_chars=1000)
        foto = st.file_uploader("Adjuntar foto · hasta 5 MB", type=["jpg", "jpeg", "png"])
        enviar_consulta = st.form_submit_button("Consultar")
    if enviar_consulta:
        enviar(texto, foto)
    if st.button("Nueva conversación", key="reiniciar"):
        s.historial = []
        elegir(None)
        st.rerun()


st.html(RAIZ / "estilos.css")
with st.container(key="navegacion"):
    marca, nav, bolsa = st.columns([1, 3, 1], vertical_alignment="center")
    marca.html('<div class="syd-logo">SYD</div>')
    filtro = nav.radio("Categorías", list(categorias), horizontal=True, label_visibility="collapsed", key="categoria")
    if bolsa.button(f"Carrito ({sum(s.carrito.values())})", key="bolsa", icon=":material/shopping_bag:"):
        mostrar_carrito()

st.html(f'<section class="syd-portada"><div><h1>Periféricos para tu escritorio</h1>'
        f'<a href="#catalogo" target="_self">Ver catálogo</a></div>'
        f'<img src="{imagen("portada.webp", 900)}" alt="Escritorio con monitor, teclado y mouse"></section>')

tienda, panel = st.columns([2.65, 1], gap="medium")
with tienda:
    st.html('<h2 class="syd-section" id="catalogo">Catálogo</h2>')
    visibles = [p for p in catalogo if not categorias[filtro] or p["clase"] == categorias[filtro]]
    columnas = st.columns(3)
    for columna, p in zip(columnas, visibles):
        with columna:
            st.html(f'<article class="syd-card"><img alt="{escape(p["nombre"])}" src="{imagen(p["imagen"], 560)}">'
                    f'<h3>{escape(p["nombre"])}</h3><p>{escape(p["resumen"])}</p>'
                    f'<strong>{precio(p["precio_mxn"])}</strong></article>')
            if st.button("Ver ficha", key="ficha_" + p["id"]):
                ficha(p)
            st.button("Consultar con ChatSYD", key="elegir_" + p["id"], on_click=elegir, args=(p["id"],))
            if s.sku == p["id"]:
                st.markdown("[Ir a la consulta ↓](#chat-syd)")
    st.caption("Catálogo de demostración · Precios en MXN")
with panel.container(key="asistente"):
    asistente()

