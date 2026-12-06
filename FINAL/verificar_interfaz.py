"""Valida el catálogo Streamlit contra la API Flask en ejecución."""
from pathlib import Path
from streamlit.testing.v1 import AppTest


def consultar(app, texto):
    """Envía el formulario real y verifica que la interfaz reciba respuesta."""
    app.text_input[0].input(texto)
    next(b for b in app.button if b.label == "Consultar").click().run()
    assert not app.exception and not app.error
    return app.session_state["historial"][-1][1]


app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=60).run()
assert not app.exception
assert "Hola" in consultar(app, "hola")
app.radio(key="categoria").set_value("Teclados").run()
assert not any(b.key == "ficha_mouse-inalambrico" for b in app.button)
app.button(key="elegir_teclado-compacto").click().run()
assert app.session_state["sku"] == "teclado-compacto"
assert "$1,490 MXN" in consultar(app, "precio")
assert "teclado" in consultar(app, "garantía").lower()
app.button(key="ficha_teclado-compacto").click().run()
app.button(key="agregar").click().run()
assert app.session_state["carrito"] == {"teclado-compacto": 1}
app.button(key="bolsa").click().run()
app.button(key="restar_teclado-compacto").click().run()
assert not app.session_state["carrito"]
app.button(key="reiniciar").click().run()
assert app.session_state["historial"] == [] and app.session_state["sku"] is None
assert not app.exception
print("Interfaz verificada: catálogo, selección, consultas HTTP, carrito y nueva conversación.")

