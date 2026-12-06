#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ChatSyd 2.0: chatbot 
Instalar dependencias: python -m pip install -r requirements.txt
Ejecutar: python ChatSyd2.0.py
La primera ejecución necesita internet para descargar las stopwords de NLTK.
"""

import re
import unicodedata
import joblib
import sklearn
from datetime import datetime
from pathlib import Path
import nltk
from nltk.corpus.reader import WordListCorpusReader
from nltk.stem.snowball import SpanishStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# En el script, usa su ubicación aunque se ejecute desde otra carpeta.
# En Jupyter, abre el cuaderno con requirements.txt en la carpeta de trabajo.
CARPETA_PROYECTO = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
CARPETA_DATOS = CARPETA_PROYECTO / "nltk_data"
nltk.data.path.insert(0, str(CARPETA_DATOS))
CARPETA_STOPWORDS = CARPETA_DATOS / "corpora" / "stopwords"

# Descarga en el proyecto, aunque exista otra copia global de las stopwords.
if not (CARPETA_STOPWORDS / "spanish").is_file():
    CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
    if not nltk.download("stopwords", download_dir=str(CARPETA_DATOS), quiet=True):
        raise RuntimeError("Se necesita internet para descargar las stopwords de NLTK.")

# Lee explícitamente la copia local; no depende de la configuración global.
stopwords_locales = WordListCorpusReader(str(CARPETA_STOPWORDS), ["spanish"], encoding="utf-8")
PALABRAS_VACIAS = stopwords_locales.words("spanish")


def normalizar(texto):
    # Unifica Unicode, mayúsculas y vocales acentuadas. Conserva la ñ.
    texto = unicodedata.normalize("NFKC", texto).lower()
    return texto.translate(str.maketrans("áéíóúü", "aeiouu"))


STOPWORDS = {normalizar(palabra) for palabra in PALABRAS_VACIAS}
STEMMER = SpanishStemmer()


def tokenizar(texto):
    # Separa palabras y números; omite signos y guiones bajos.
    return re.findall(r"[^\W_]+", texto, flags=re.UNICODE)


def detalle_preprocesamiento(texto):
    # Guarda cada etapa para poder mostrar cómo se transforma la consulta.
    normalizado = normalizar(texto)
    tokens = tokenizar(normalizado)
    sin_stopwords = [palabra for palabra in tokens if palabra not in STOPWORDS]
    raices = [STEMMER.stem(palabra) for palabra in sin_stopwords]
    return {
        "Original": texto,
        "Normalizado": normalizado,
        "Tokens": tokens,
        "Sin stopwords": sin_stopwords,
        "Raíces": " ".join(raices),
    }


def preprocesar_texto(texto):
    # El motor usa las mismas raíces que aparecen en el archivo de evidencia.
    return detalle_preprocesamiento(texto)["Raíces"]


# ============================================================
# CHATBOT-SYD 1.0
# BASE DE CONOCIMIENTO
# ============================================================


BASE = [

    # --------------------------------------------------------
    # REGLA 1: SALIR
    # --------------------------------------------------------
    (
        "salir",

        r"^\s*(?:salir|adi[oó]s|hasta luego)[.!?\s]*$",

        "Gracias por consultar Chatbot-SYD 2.0. "
        "Hasta luego."
    ),


    # --------------------------------------------------------
    # REGLA 2: CONSULTA VACÍA
    # --------------------------------------------------------
    (
        "vacio",

        r"^\s*$",

        "Escribe una consulta o escribe ayuda "
        "para ver los temas."
    ),


    # --------------------------------------------------------
    # REGLA 3: CONTACTAR A UN ASESOR
    # --------------------------------------------------------
    (
        "asesor",

        r".*\b(?:asesor|humano|contacto|seguimiento)\b.*",

        "Usa el formulario de contacto del sitio "
        "de la empresa. "
        "Indica producto o servicio, necesidad "
        "y presupuesto. "
        "Este prototipo no envía solicitudes "
        "ni registra datos."
    ),


    # --------------------------------------------------------
    # REGLA 4: GARANTÍA
    # --------------------------------------------------------
    (
        "garantia",

        r".*\b(?:garant[ií]a|garant[ií]as|devoluci[oó]n)\b.*",

        "Solicita al asesor la garantía aplicable, "
        "su duración, exclusiones y procedimiento. "
        "No hay una política cargada."
    ),


    # --------------------------------------------------------
    # REGLA 5: DISPONIBILIDAD
    # --------------------------------------------------------
    (
        "disponibilidad",

        r".*\b(?:disponibilidad|disponible|stock|existencias)\b.*",

        "Confirma con un asesor el producto, "
        "variante y cantidad. "
        "No tengo acceso al inventario en tiempo real."
    ),


    # --------------------------------------------------------
    # REGLA 6: PRECIO
    # --------------------------------------------------------
    (
        "precio",

        r".*\b(?:precio|precios|costo|cu[aá]nto cuesta)\b.*",

        "Consulta el precio vigente y solicita "
        "una cotización al asesor. "
        "Confirma impuestos y cargos adicionales; "
        "no tengo tarifas cargadas."
    ),


    # --------------------------------------------------------
    # REGLA 7: CONTRATACIÓN
    # --------------------------------------------------------
    (
        "contratacion",

        r".*\b(?:contratar|contrataci[oó]n|condiciones|comprar)\b.*",

        "Antes de comprar o contratar, confirma "
        "alcance, precio final, forma de pago "
        "y condiciones con la empresa. "
        "No proceso compras."
    ),


    # --------------------------------------------------------
    # REGLA 8: SELECCIÓN DE PRODUCTOS
    # --------------------------------------------------------
    (
        "seleccion",

        r".*\b(?:elegir|recomienda|recomiendas|presupuesto|opciones)\b.*",

        "Compara las opciones por uso previsto, "
        "características y presupuesto. "
        "Para recomendar un artículo concreto "
        "se necesita el catálogo y la validación "
        "de un asesor."
    ),


    # --------------------------------------------------------
    # REGLA 9: CARACTERÍSTICAS
    # --------------------------------------------------------
    (
        "caracteristicas",

        r".*\b(?:caracter[ií]sticas|detalles|cat[aá]logo)\b.*",

        "Revisa la ficha del producto o servicio: "
        "funciones, alcance y requisitos. "
        "Pide al asesor los detalles "
        "que no aparezcan allí."
    ),


    # --------------------------------------------------------
    # REGLA 10: HORARIO
    # --------------------------------------------------------
    (
        "horario",

        r".*\b(?:horario|horarios|atenci[oó]n)\b.*",

        "Puedo orientar mientras el programa "
        "esté abierto. "
        "Confirma el horario del equipo comercial "
        "en el sitio de la empresa."
    ),


    # --------------------------------------------------------
    # REGLA 11: AYUDA
    # --------------------------------------------------------
    (
        "ayuda",

        r".*\b(?:ayuda|men[uú])\b.*",

        "Temas: características, precio, "
        "disponibilidad, garantía, contratación, "
        "elegir, horario y asesor. "
        "Para terminar: salir."
    ),


    # --------------------------------------------------------
    # REGLA 12: SALUDO
    # --------------------------------------------------------
    (
        "saludo",

        r"^\s*(?:hola|buenos d[ií]as|buenas tardes)[.!?\s]*$",

        "Hola, soy Chatbot-SYD 2.0. "
        "Escribe ayuda para ver mis temas."
    ),


    # --------------------------------------------------------
    # REGLA 13: AGRADECIMIENTO
    # --------------------------------------------------------
    (
        "gracias",

        r"^\s*(?:gracias|muchas gracias)[.!?\s]*$",

        "Con gusto. "
        "Puedes hacer otra consulta o escribir salir."
    ),


    # --------------------------------------------------------
    # REGLA 14: CONSULTA DESCONOCIDA
    # --------------------------------------------------------
    (
        "desconocido",

        r"(?s)^.*$",

        "No pude identificar con suficiente claridad la intención de esa consulta. "
        "Escribe ayuda o asesor. "
        "Consulta un tema por mensaje."
    )
]


# Los ejemplos se editan en datos_textuales/*.csv, no dentro del código.
# Validación y prueba se leen para comprobar separación; nunca se usan para fit.
UMBRAL_PROBABILIDAD = 0.30
MARGEN_MINIMO = 0.05


def leer_conjuntos_textuales():
    import sys
    if str(CARPETA_PROYECTO) not in sys.path:
        sys.path.insert(0, str(CARPETA_PROYECTO))
    from datos_textuales import cargar_datos
    controles = {"salir", "vacio", "saludo", "gracias", "desconocido"}
    intenciones = [nombre for nombre, _, _ in BASE if nombre not in controles]
    return cargar_datos(CARPETA_PROYECTO, preprocesar_texto, intenciones)


def obtener_entrenamiento():
    # Solo este CSV enseña vocabulario, IDF y asociaciones al clasificador.
    filas = leer_conjuntos_textuales()["entrenamiento"]
    textos = [fila["texto"] for fila in filas]
    etiquetas = [fila["intencion"] for fila in filas]
    return textos, etiquetas


def crear_vectorizador_tfidf(textos=None):
    # Aprende el vocabulario solo de los ejemplos de entrenamiento.
    if textos is None:
        textos, _ = obtener_entrenamiento()
    documentos = [preprocesar_texto(texto) for texto in textos]
    vectorizador = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        norm="l2",
    )
    vectorizador.fit(documentos)
    return vectorizador


def representar_texto_tfidf(texto, vectorizador):
    # Transforma la consulta sin volver a entrenar ni cambiar el vocabulario.
    # Devuelve una fila numérica: cada columna corresponde a una raíz del texto.
    texto_procesado = preprocesar_texto(texto)
    return vectorizador.transform([texto_procesado])


def guardar_modelo(chatbot, ruta):
    # Guarda el clasificador y el vectorizador en formato joblib.
    # Primero escribe un temporal; solo reemplaza el modelo si terminó de guardar.
    temporal = ruta.with_suffix(".tmp")
    joblib.dump(chatbot, temporal, compress=3)
    temporal.replace(ruta)


def crear_chatbot():
    carpeta = CARPETA_PROYECTO / "modelos"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / "modelo_naivebayes.joblib"
    textos, etiquetas = obtener_entrenamiento()
    # Evita contar dos veces ejemplos que producen las mismas raíces y etiqueta.
    ejemplos = list(dict.fromkeys(
        (preprocesar_texto(texto), etiqueta)
        for texto, etiqueta in zip(textos, etiquetas)
        if preprocesar_texto(texto)
    ))
    documentos = [texto for texto, _ in ejemplos]
    clases = sorted({etiqueta for _, etiqueta in ejemplos})
    chatbot = None
    if ruta.exists():
        # Carga únicamente el archivo de modelo entrenado.
        chatbot = joblib.load(ruta)
        if chatbot.get("formato") != 1 or chatbot.get("version_sklearn") != sklearn.__version__:
            raise ValueError("Modelo incompatible: conserva una copia y usa la versión original de scikit-learn.")

    reconstruir = chatbot is None
    nuevos = ejemplos
    if chatbot is not None:
        anteriores = set(chatbot["ejemplos_aprendidos"])
        nuevos = [ejemplo for ejemplo in ejemplos if ejemplo not in anteriores]
        vocabulario = chatbot["vectorizador"].vocabulary_
        hay_raices_nuevas = any(raiz not in vocabulario for texto, _ in nuevos for raiz in texto.split())
        # partial_fit requiere las mismas columnas y clases. Si cambian, reconstruye
        # con todos los ejemplos actuales para no mezclar vocabularios incompatibles.
        reconstruir = (
            hay_raices_nuevas
            or clases != list(chatbot["clasificador"].classes_)
            or not anteriores.issubset(set(ejemplos))
        )

    if reconstruir:
        vectorizador = TfidfVectorizer(
            tokenizer=str.split, token_pattern=None, lowercase=False, norm="l2"
        )
        matriz = vectorizador.fit_transform(documentos)
        clasificador = MultinomialNB(alpha=0.1, fit_prior=False)
        clasificador.partial_fit(matriz, [etiqueta for _, etiqueta in ejemplos], classes=clases)
        chatbot = {"vectorizador": vectorizador, "clasificador": clasificador}
        estado = "Entrenamiento completo: modelo nuevo o cambio de vocabulario, clases o ejemplos"
    elif nuevos:
        # Aprendizaje incremental: agrega solo ejemplos etiquetados aún no vistos.
        # Conserva el vocabulario y los pesos IDF del vectorizador guardado.
        matriz = chatbot["vectorizador"].transform([texto for texto, _ in nuevos])
        chatbot["clasificador"].partial_fit(matriz, [etiqueta for _, etiqueta in nuevos])
        estado = f"Entrenamiento incremental: {len(nuevos)} ejemplos nuevos"
    else:
        estado = "Modelo cargado: no hay ejemplos etiquetados nuevos"

    chatbot.update({
        "respuestas": {nombre: respuesta for nombre, _, respuesta in BASE},
        "ejemplos_aprendidos": ejemplos,
        "formato": 1,
        "version_sklearn": sklearn.__version__,
        "ultima_actualizacion": datetime.now().isoformat(timespec="seconds"),
        "estado_entrenamiento": estado,
    })
    # Identifica el archivo exacto de entrenamiento utilizado.
    from datos_textuales import huella_csv
    chatbot["fuente_entrenamiento"] = "datos_textuales/entrenamiento.csv"
    chatbot["entrenamiento_sha256"] = huella_csv(CARPETA_PROYECTO / chatbot["fuente_entrenamiento"])
    guardar_modelo(chatbot, ruta)
    return chatbot


def texto_de_control(texto):
    # Mantiene stopwords: "hasta luego" debe reconocerse completo.
    return " ".join(tokenizar(normalizar(texto)))


def detectar_intencion(chatbot, texto):
    # Las entradas vacías y expresiones de control conservan reglas explícitas.
    # Así una predicción nunca termina la conversación por accidente.
    if not texto.strip():
        return "vacio", None, "Entrada vacía"
    for nombre, patron, _ in BASE:
        if nombre in ("salir", "saludo", "gracias"):
            if re.fullmatch(patron, texto_de_control(texto)):
                return nombre, None, "Regla de control"

    vector = representar_texto_tfidf(texto, chatbot["vectorizador"])
    if vector.nnz == 0:
        return "desconocido", None, "Sin raíces conocidas en el vocabulario"

    clasificador = chatbot["clasificador"]
    probabilidades = clasificador.predict_proba(vector)[0]
    orden = probabilidades.argsort()
    mejor = orden[-1]
    probabilidad = float(probabilidades[mejor])
    margen = probabilidad - float(probabilidades[orden[-2]])
    candidata = str(clasificador.classes_[mejor])
    # Estas probabilidades son estimaciones del modelo, no garantías de acierto.
    if probabilidad < UMBRAL_PROBABILIDAD or margen < MARGEN_MINIMO:
        return "desconocido", probabilidad, f"Predicción incierta; candidata: {candidata}"
    return candidata, probabilidad, "Naive Bayes"


def responder(chatbot, texto):
    intencion, _, _ = detectar_intencion(chatbot, texto)
    return chatbot["respuestas"][intencion]


def es_salida(texto):
    # Usa el mismo texto de control que responder para cerrar la conversación.
    return re.fullmatch(BASE[0][1], texto_de_control(texto)) is not None


def registrar_preprocesamiento(archivo, texto, vectorizador):
    # Registra solo los mensajes reales de la conversación.
    detalle = detalle_preprocesamiento(texto)
    for etapa, valor in detalle.items():
        archivo.write(f"{etapa}: {valor}\n")

    vector = representar_texto_tfidf(texto, vectorizador)
    terminos = vectorizador.get_feature_names_out()
    valores = vector.toarray()[0]
    # Para facilitar la lectura, muestra únicamente los pesos distintos de cero.
    pesos = {termino: round(float(valor), 6)
             for termino, valor in zip(terminos, valores) if valor > 0}
    archivo.write(f"TF-IDF (raíz: peso): {pesos}\n")
    archivo.write(f"Dimensión del vector: {vector.shape[1]}\n")
    # Las palabras nuevas no tienen columna en el vocabulario aprendido.
    fuera = sorted(set(detalle["Raíces"].split()) - set(terminos))
    archivo.write(f"Raíces fuera del vocabulario: {fuera}\n")
    if vector.nnz == 0:
        archivo.write("Vector cero: no quedaron raíces presentes en el vocabulario.\n")
    archivo.write("\n")
    archivo.flush()


def iniciar_componente_visual():
    # El texto sigue funcionando aunque falte una dependencia del componente visual.
    try:
        import sys
        if str(CARPETA_PROYECTO) not in sys.path:
            sys.path.insert(0, str(CARPETA_PROYECTO))
        import visual_syd
        return visual_syd, visual_syd.iniciar_sesion(CARPETA_PROYECTO)
    except (ImportError, OSError) as error:
        import json
        carpeta = CARPETA_PROYECTO / "resultados" / "visual" / datetime.now().strftime("%Y%m%d_%H%M%S_%f_error")
        carpeta.mkdir(parents=True, exist_ok=True)
        (carpeta / "estado.json").write_text(json.dumps({"estado": "no_evaluado", "motivo": str(error)}, ensure_ascii=False), encoding="utf-8")
        print(f"Componente visual no disponible: {error}. Revisa requirements.txt.")
        return None, None


def atender_consulta_visual(texto, modulo, sesion):
    # Comandos sencillos para conectar una imagen con una respuesta en español.
    consulta = texto.strip()
    if consulta.lower() == "resultado imagen":
        return (sesion or {}).get("ultima_respuesta") or "Todavía no se ha clasificado una imagen en esta conversación."
    partes = consulta.split(maxsplit=1)
    if not partes or partes[0].lower() != "imagen":
        return None  # Las demás consultas siguen hacia Naive Bayes.
    if len(partes) < 2:
        return 'Escribe imagen seguida de la ruta, por ejemplo: imagen "C:\\syd\\foto.jpg"'
    if modulo is None:
        return "El componente visual no está disponible. Instala los requerimientos."
    ruta = Path(partes[1].strip().strip('"').strip("'"))
    if not ruta.is_absolute():
        ruta = CARPETA_PROYECTO / ruta
    try:
        return modulo.procesar_imagen(sesion, ruta)
    except (OSError, ValueError, RuntimeError) as error:
        return f"No pude clasificar la imagen: {error}"


def main():
    # El modo "w" borra la evidencia anterior al comenzar cada conversación.
    carpeta_resultados = CARPETA_PROYECTO / "resultados"
    carpeta_resultados.mkdir(parents=True, exist_ok=True)
    ruta = carpeta_resultados / "preprocesamiento.txt"
    with ruta.open("w", encoding="utf-8") as archivo:
        archivo.write("ChatSyd 2.0 - Evidencia de la ejecución actual\n\n")
        modulo_visual, sesion_visual = iniciar_componente_visual()
        chatbot = crear_chatbot()
        vectorizador = chatbot["vectorizador"]
        print(chatbot["estado_entrenamiento"])
        print(f"Modelo guardado en: {CARPETA_PROYECTO / 'modelos' / 'modelo_naivebayes.joblib'}")
        archivo.write("CONSULTAS DE ESTA CONVERSACIÓN\n\n")
        archivo.flush()
        print("==============================================================")
        print("Chatbot-SYD 2.0 | Orientación comercial General y de Imagenes")
        print("Escribe Ayuda para ver los temas o Salir para terminar.")
        print(f"Evidencia de preprocesamiento: {ruta}")
        print('Para reconocer una foto: imagen "ruta de la foto".') 
        print('Para repetir el resultado: resultado imagen.')
        while True:
            try:
                texto = input("Cliente: ")
            except (EOFError, KeyboardInterrupt):
                print("\nSYD: Conversación finalizada.")
                break
            registrar_preprocesamiento(archivo, texto, vectorizador)
            respuesta_visual = atender_consulta_visual(texto, modulo_visual, sesion_visual)
            if respuesta_visual is not None:
                archivo.write(f"Componente: visual\nRespuesta del chatbot: {respuesta_visual}\n\n")
                archivo.flush()
                print("SYD:", respuesta_visual)
                continue
            intencion, probabilidad, motivo = detectar_intencion(chatbot, texto)
            respuesta = chatbot["respuestas"][intencion]
            archivo.write(f"Intención detectada: {intencion}\n")
            archivo.write(f"Método o motivo: {motivo}\n")
            if probabilidad is not None:
                archivo.write(f"Probabilidad estimada de la candidata: {probabilidad:.4f}\n")
            archivo.write(f"Respuesta del chatbot: {respuesta}\n\n")
            archivo.flush()
            print("SYD:", respuesta)
            if es_salida(texto):
                break


if __name__ == "__main__":
    main()
