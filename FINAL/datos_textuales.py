"""Lectura y validación de los CSV del componente conversacional."""
import csv
import hashlib
from pathlib import Path

PARTICIONES = ('entrenamiento', 'validacion', 'prueba')
COLUMNAS = ['id', 'texto', 'intencion', 'grupo', 'origen']


def huella_csv(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def cargar_datos(proyecto, preprocesar, intenciones):
    # Revisa las tres particiones, pero no las mezcla ni entrena con ellas.
    datos, ids, grupos, firmas = {}, set(), {}, {}
    for particion in PARTICIONES:
        ruta = Path(proyecto) / 'datos_textuales' / f'{particion}.csv'
        if not ruta.is_file():
            raise FileNotFoundError(f'Falta el conjunto textual: {ruta}')
        with ruta.open(encoding='utf-8-sig', newline='') as archivo:
            lector = csv.DictReader(archivo)
            if lector.fieldnames != COLUMNAS:
                raise ValueError(f'{ruta.name}: las columnas deben ser {COLUMNAS}')
            filas = []
            for numero, fila in enumerate(lector, start=2):
                if None in fila or any(not isinstance(fila[c], str) or not fila[c].strip() for c in COLUMNAS):
                    raise ValueError(f'{ruta.name}, fila {numero}: campos vacíos o formato incorrecto.')
                fila = {k: v.strip() for k, v in fila.items()}
                if fila['id'] in ids:
                    raise ValueError(f'ID repetido: {fila["id"]}')
                ids.add(fila['id'])
                permitidas = set(intenciones)
                if particion != 'entrenamiento':
                    permitidas.add('desconocido')
                if fila['intencion'] not in permitidas:
                    raise ValueError(f'{fila["id"]}: intención no permitida {fila["intencion"]}')
                grupo = fila['grupo']
                if grupo in grupos and grupos[grupo] != particion:
                    raise ValueError(f'El grupo {grupo} aparece en más de una partición.')
                grupos[grupo] = particion
                # TF-IDF de unigramas ignora el orden: detecta también palabras reordenadas.
                firma = tuple(sorted(preprocesar(fila['texto']).split()))
                if not firma:
                    raise ValueError(f'{fila["id"]}: el texto queda vacío tras preprocesarlo.')
                if firma in firmas:
                    otra_particion, otra_intencion, otro_id = firmas[firma]
                    if otra_particion != particion or otra_intencion != fila['intencion']:
                        raise ValueError(f'Ejemplos solapados o contradictorios: {otro_id} y {fila["id"]}')
                    raise ValueError(f'Ejemplos equivalentes tras preprocesamiento: {otro_id} y {fila["id"]}')
                firmas[firma] = (particion, fila['intencion'], fila['id'])
                filas.append(fila)
        if not filas:
            raise ValueError(f'{ruta.name} está vacío.')
        faltantes = set(intenciones) - {f['intencion'] for f in filas}
        if faltantes:
            raise ValueError(f'{ruta.name}: faltan intenciones {sorted(faltantes)}')
        datos[particion] = filas
    return datos
