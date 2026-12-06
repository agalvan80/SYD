#!/usr/bin/env bash
# Instala la aplicación con el Python del servidor y comprueba la integración.
set -euo pipefail
cd "$(dirname "$0")"
raiz="$(pwd -P)"
python3 -c 'import sys,platform; assert sys.version_info[:2] == (3,14) and platform.machine() == "x86_64", "Se requiere Python 3.14 en x86_64"'
python3 --version
python3 -m venv .venv
py="$raiz/.venv/bin/python"
"$py" -m pip install --upgrade pip
"$py" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0
"$py" -m pip install -r requirements.txt
"$py" -m pip check
corpus=nltk_data/corpora/stopwords/spanish
chmod go-w "$corpus"
echo "6125eadf28ba664a60bf4296147bcbd40b80be93670056fdb229960ac15e2310  $corpus" | sha256sum -c -
"$py" preparar_texto.py
"$py" -m pip freeze > evidencia/versiones-vps.txt
mkdir -p "$HOME/.config/systemd/user"
for servicio in api web; do
    unidad="$HOME/.config/systemd/user/syd-$servicio.service"
    if [[ -e "$unidad" ]] && ! grep -Fxq "WorkingDirectory=$raiz" "$unidad"; then
        echo "Ya existe otra unidad SYD en $unidad. Revisa su ruta antes de continuar."
        exit 1
    fi
done
for servicio in api web; do
    comando="$raiz/.venv/bin/gunicorn --workers 1 --threads 1 --timeout 90 --bind 127.0.0.1:8512 api:app"
    if [[ "$servicio" == web ]]; then
        comando="$py -m streamlit run app.py --server.address=127.0.0.1 --server.port=8511 --server.headless=true --server.maxUploadSize=5 --browser.gatherUsageStats=false"
    fi
    cat > "$HOME/.config/systemd/user/syd-$servicio.service" <<EOF
[Unit]
Description=ChatSYD $servicio
[Service]
WorkingDirectory=$raiz
Environment=OMP_NUM_THREADS=2
Environment=PYTHONUNBUFFERED=1
ExecStart=$comando
[Install]
WantedBy=default.target
EOF
done
systemctl --user daemon-reload
systemctl --user enable syd-api syd-web
systemctl --user restart syd-api syd-web
curl --retry 30 --retry-connrefused --retry-delay 2 -fsS http://127.0.0.1:8512/salud
curl --retry 15 --retry-connrefused --retry-delay 2 -fsS http://127.0.0.1:8511/_stcore/health
"$py" validar.py --url http://127.0.0.1:8512 --salida evidencia/vps.json
"$py" verificar_interfaz.py
"$py" - <<'PY'
import json
from pathlib import Path
base = json.loads(Path("evidencia/local.json").read_text())
nueva = json.loads(Path("evidencia/vps.json").read_text())
for modulo in ("vision", "chatbot"):
    assert base[modulo]["clases"] == nueva[modulo]["clases"]
    assert base[modulo]["matriz"] == nueva[modulo]["matriz"], f"Revisar discrepancias en {modulo}"
print("Aceptación: modelos, REST e interfaz verificados.")
PY

