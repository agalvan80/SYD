"""Inferencia de ChatSYD y coordinación de la consulta comercial."""
from pathlib import Path
import joblib
import sklearn
import torch
from PIL import Image, ImageOps
import chat_original as chat
import visual_syd as visual

RAIZ = Path(__file__).resolve().parent
CLASES = {"monitor", "mouse", "teclado"}
UMBRAL_VISUAL = 0.70


class Motor:
    def __init__(self):
        """Carga modelos confiables del proyecto una sola vez por proceso."""
        self.bot = joblib.load(RAIZ / "modelos/modelo_naivebayes.joblib")
        if self.bot["version_sklearn"] != sklearn.__version__:
            raise RuntimeError("Reconstruye el modelo textual con preparar_texto.py.")
        self.red, datos = visual.cargar_modelo(RAIZ)
        self.clases = datos["clases"]
        if set(self.clases) != CLASES:
            raise ValueError("Las clases del modelo visual son incompatibles.")
        self.transformar = visual.PESOS.transforms()

    def clasificar(self, archivo):
        """Valida y transforma una imagen en memoria antes de usar ResNet50."""
        try:
            with Image.open(archivo) as original:
                if original.format not in {"JPEG", "PNG"} or original.width * original.height > 12_000_000:
                    raise ValueError("Usa JPG o PNG de hasta 12 megapíxeles.")
                imagen = ImageOps.exif_transpose(original).convert("RGB")
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError("El archivo no contiene una imagen JPG o PNG válida.") from error
        lote = self.transformar(imagen).unsqueeze(0).to(visual.dispositivo())
        with torch.inference_mode():
            probabilidades = self.red(lote).softmax(1)[0]
        indice = int(probabilidades.argmax())
        return {"clase": self.clases[indice], "puntuacion": float(probabilidades[indice])}

    def consultar(self, texto, anterior=None, archivo=None):
        """Combina la intención y la última clase aceptada de esta conversación."""
        if not isinstance(texto, str) or len(texto) > 1000:
            raise ValueError("Escribe hasta 1000 caracteres.")
        if anterior and anterior not in CLASES:
            raise ValueError("Contexto visual inválido.")
        texto = texto.strip()
        if not texto and archivo is None:
            raise ValueError("Escribe una pregunta o adjunta una imagen.")
        foto = self.clasificar(archivo) if archivo is not None else None
        producto = anterior or None
        if foto:
            producto = foto["clase"] if foto["puntuacion"] >= UMBRAL_VISUAL else None
        if texto.casefold() == "resultado imagen":
            intencion = "resultado_imagen"
            respuesta = f"El último producto identificado es {producto}." if producto else "Todavía no hay un producto identificado."
        elif texto:
            intencion, _, _ = chat.detectar_intencion(self.bot, texto)
            respuesta = self.bot["respuestas"][intencion]
        else:
            intencion, respuesta = "imagen", ""
        accion, mensaje = reaccionar(intencion, producto, foto)
        if intencion == "salir":
            producto = None
        return dict(intencion=intencion, respuesta=" ".join(filter(None, [mensaje, respuesta])),
                    producto=producto, visual=foto, accion=accion)


def reaccionar(intencion, producto, foto):
    """Aplica la primera regla válida y devuelve la acción y su explicación."""
    if intencion == "salir":
        return "cerrar", ""
    if foto and not producto:
        return "pedir_foto", "Sube otra foto con un solo periférico bien iluminado."
    if intencion == "desconocido":
        return "aclarar", ""
    if intencion in {"precio", "disponibilidad", "garantia", "asesor", "contratacion"}:
        return "orientar_a_asesor", f"Sobre el posible {producto}:" if producto else ""
    if foto and producto:
        return "identificar", f"La foto parece mostrar un {producto}."
    return "responder", ""

