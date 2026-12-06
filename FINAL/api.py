"""Servicio REST de inferencia para Streamlit."""
from time import perf_counter
from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException
from motor import Motor

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024
motor = Motor()


@app.before_request
def iniciar_reloj():
    """Inicia la medición para el registro técnico."""
    g.inicio = perf_counter()


@app.after_request
def registrar(respuesta):
    """Registra únicamente ruta conocida, estado y duración."""
    regla = request.url_rule
    app.logger.warning("%s %s %.1f ms", regla.rule if regla else "otra",
                       respuesta.status_code, (perf_counter() - g.inicio) * 1000)
    return respuesta


@app.errorhandler(Exception)
def manejar_error(error):
    """Unifica los errores HTTP, de entrada y de inferencia."""
    if isinstance(error, HTTPException):
        mensaje = "La carga supera el límite." if error.code == 413 else "Solicitud HTTP no válida."
        return jsonify(error=mensaje), error.code
    if isinstance(error, ValueError):
        return jsonify(error=str(error)), 400
    return jsonify(error="Error interno de inferencia."), 500


@app.get("/salud")
def salud():
    """La API acepta tráfico solo después de cargar ambos modelos."""
    return jsonify(estado="listo", modelos=["texto", "vision"])


@app.post("/consulta")
def consulta():
    """Acepta texto, contexto y foto opcional mediante formulario multipart."""
    foto = request.files.get("imagen")
    if foto is not None:
        foto.stream.seek(0, 2)
        grande = foto.stream.tell() > 5 * 1024 * 1024
        foto.stream.seek(0)
        if grande:
            return jsonify(error="Elige una imagen de hasta 5 MB."), 413
    return jsonify(motor.consultar(request.form.get("texto", ""),
                                   request.form.get("producto"), foto))

