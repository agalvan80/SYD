"""Adapta el entrenamiento textual al scikit-learn disponible en el servidor."""
import os
import tempfile
from pathlib import Path
import shutil
import sklearn
import chat_original as chat


def preparar():
    """Entrena solo con el CSV original y reemplaza el artefacto al terminar."""
    original = chat.CARPETA_PROYECTO
    destino = original / "modelos/modelo_naivebayes.joblib"
    with tempfile.TemporaryDirectory(dir=destino.parent) as temporal:
        chat.CARPETA_PROYECTO = Path(temporal)
        try:
            shutil.copytree(original / "datos_textuales", Path(temporal) / "datos_textuales")
            modelo = chat.crear_chatbot()
            assert modelo["version_sklearn"] == sklearn.__version__
            os.replace(Path(temporal) / "modelos" / destino.name, destino)
        finally:
            chat.CARPETA_PROYECTO = original


if __name__ == "__main__":
    preparar()

