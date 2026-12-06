"""Evalúa el motor local o el servicio HTTP contra las particiones de prueba."""
import argparse
import csv
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter
import requests
from sklearn.metrics import classification_report, confusion_matrix

RAIZ = Path(__file__).resolve().parent


def evaluar(url):
    """Ejecuta los mismos casos por llamada directa o por la API desplegada."""
    if not url:
        from motor import Motor
        motor = Motor()

    def consultar(texto="", foto=None, producto=None):
        if not url:
            return motor.consultar(texto, producto, foto)
        archivos = {"imagen": ("foto", foto)} if foto is not None else None
        r = requests.post(url + "/consulta", data={"texto": texto, "producto": producto or ""},
                          files=archivos, timeout=45)
        r.raise_for_status()
        return r.json()

    def medir(etiquetas, predicciones, tiempos):
        clases = sorted(set(etiquetas + predicciones))
        return {"n": len(etiquetas), "aciertos": sum(a == b for a, b in zip(etiquetas, predicciones)),
                "clases": clases, "matriz": confusion_matrix(etiquetas, predicciones, labels=clases).tolist(),
                "reporte": classification_report(etiquetas, predicciones, labels=clases, output_dict=True, zero_division=0),
                "mediana_ms": round(median(tiempos), 2), "max_ms": round(max(tiempos), 2)}

    resultado = {"via": url or "motor en proceso", "python": platform.python_version()}
    with (RAIZ / "datos_textuales/prueba.csv").open(encoding="utf-8-sig") as f:
        filas = list(csv.DictReader(f))
    reales, pred, tiempos = [], [], []
    for fila in filas:
        inicio = perf_counter()
        r = consultar(fila["texto"])
        tiempos.append((perf_counter() - inicio) * 1000)
        reales.append(fila["intencion"])
        pred.append(r["intencion"])
    resultado["chatbot"] = medir(reales, pred, tiempos)
    resultado["aceptadas"] = sum(x != "desconocido" for x in pred)
    resultado["aceptadas_correctas"] = sum(a == b and b != "desconocido" for a, b in zip(reales, pred))
    reales, pred, tiempos = [], [], []
    ejemplo = None
    for ruta in sorted((RAIZ / "pruebas/test").rglob("*.jpg")):
        with ruta.open("rb") as f:
            inicio = perf_counter()
            r = consultar(foto=f)
            tiempos.append((perf_counter() - inicio) * 1000)
        reales.append(ruta.relative_to(RAIZ / "pruebas/test").parts[0])
        pred.append(r["visual"]["clase"])
        if ejemplo is None and r["producto"] == ruta.relative_to(RAIZ / "pruebas/test").parts[0]:
            ejemplo = ruta
    resultado["vision"] = medir(reales, pred, tiempos)
    with ejemplo.open("rb") as f:
        combinado = consultar("garantía", f)
    producto = combinado["producto"]
    casos = {"saludo": consultar("hola")["intencion"] == "saludo",
             "foto_y_garantia": combinado["accion"] == "orientar_a_asesor" and producto in combinado["respuesta"],
             "recordar": producto in consultar("resultado imagen", producto=producto)["respuesta"],
             "otra_sesion": consultar("resultado imagen")["producto"] is None,
             "cerrar": consultar("salir", producto=producto)["producto"] is None,
             "desconocida": consultar("xyzqqq")["accion"] == "aclarar"}
    from io import BytesIO
    for nombre, args in [("vacia", {}), ("archivo_corrupto", {"foto": BytesIO(b"123")}),
                         ("texto_largo", {"texto": "a" * 1001})]:
        try:
            consultar(**args)
            casos[nombre] = False
        except ValueError:
            casos[nombre] = not url
        except requests.HTTPError as e:
            casos[nombre] = e.response.status_code == 400
    if url:
        casos["salud"] = requests.get(url + "/salud", timeout=5).json()["estado"] == "listo"
        exceso = requests.post(url + "/consulta", files={"imagen": ("foto", bytes(7 * 1024 * 1024))}, timeout=30)
        casos["tamano_413"] = exceso.status_code == 413
    else:
        from unittest.mock import patch
        # Fija solo la puntuación visual para comprobar el límite exacto del agente.
        for puntuacion, accion in [(0.699, "pedir_foto"), (0.70, "identificar")]:
            with patch.object(motor, "clasificar", return_value={"clase": "mouse", "puntuacion": puntuacion}):
                r = consultar(foto=BytesIO(), producto="monitor")
                casos[f"umbral_{puntuacion}"] = r["accion"] == accion and r["producto"] == ("mouse" if puntuacion >= 0.70 else None)
    resultado["funcionales"] = casos
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url")
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    datos = evaluar(args.url)
    args.salida.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    print(datos["funcionales"])
    if not all(datos["funcionales"].values()):
        raise SystemExit(1)

