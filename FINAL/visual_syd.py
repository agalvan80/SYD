"""Componente visual: preparar, entrenar, evaluar e interpretar imágenes.
Ejecuta python visual_syd.py --help para consultar los comandos.
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet50_Weights, resnet50
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROYECTO = Path(__file__).resolve().parent
EXTENSIONES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
PESOS = ResNet50_Weights.IMAGENET1K_V2
SEMILLA = 42


def escribir_json(ruta, datos):
    Path(ruta).write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding='utf-8')


def escribir_csv(ruta, columnas, filas):
    with Path(ruta).open('w', newline='', encoding='utf-8-sig') as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(columnas)
        escritor.writerows(filas)


def nueva_ejecucion(proyecto, tarea):
    # Conserva un historial: cada ejecución tiene su propia carpeta.
    nombre = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + tarea
    carpeta = Path(proyecto) / 'resultados' / 'visual' / nombre
    carpeta.mkdir(parents=True, exist_ok=False)
    escribir_json(carpeta / 'estado.json', {'estado': 'iniciando', 'tarea': tarea})
    return carpeta


def abrir_rgb(ruta):
    # Corrige orientación EXIF y admite imágenes en gris o con transparencia.
    with Image.open(ruta) as imagen:
        return ImageOps.exif_transpose(imagen).convert('RGB')


def huella_imagen(ruta):
    # La huella de píxeles detecta copias idénticas aunque tengan otro nombre.
    imagen = abrir_rgb(ruta)
    return hashlib.sha256(str(imagen.size).encode() + imagen.tobytes()).hexdigest()


def huella_archivo(ruta):
    resumen = hashlib.sha256()
    with Path(ruta).open('rb') as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b''):
            resumen.update(bloque)
    return resumen.hexdigest()


def preparar_datos(origen, destino, modo, carpetas=None):
    """Respeta particiones manuales o divide grupos independientes, según el modo."""
    if modo not in ('grupos', 'particiones'):
        raise ValueError('Selecciona grupos o particiones explícitamente.')
    if modo == 'particiones':
        if carpetas is None or len(carpetas) != 3 or len(set(carpetas)) != 3:
            raise ValueError('Indica tres carpetas distintas en orden: train, val, test.')
        if any(Path(nombre).name != nombre or nombre in ('.', '..') for nombre in carpetas):
            raise ValueError('Usa nombres de carpetas, sin rutas.')
        asignacion = dict(zip(carpetas, ('train', 'val', 'test')))
    elif carpetas is not None:
        raise ValueError('--carpetas solo se utiliza con el modo particiones.')
    origen, destino = Path(origen), Path(destino)
    if destino.exists():
        raise ValueError(f'El destino ya existe: {destino}. Usa otro destino para no alterar el test.')
    if not origen.is_dir():
        raise ValueError(f'No existe la carpeta de imágenes: {origen}')
    clases = sorted(p for p in origen.iterdir() if p.is_dir())
    if len(clases) < 2:
        raise ValueError('Necesitas al menos dos clases, cada una con carpetas de grupos.')
    rng = random.Random(SEMILLA)
    plan, vistos = [], {}
    for clase in clases:
        if any(p.suffix.lower() in EXTENSIONES for p in clase.iterdir() if p.is_file()):
            raise ValueError(f'Coloca las fotos de {clase.name} dentro de subcarpetas de grupos.')
        grupos = sorted(p for p in clase.iterdir() if p.is_dir())
        if len(grupos) < 3:
            raise ValueError(f'{clase.name}: necesitas al menos 3 grupos independientes; se recomiendan muchos más.')
        if modo == 'particiones':
            # Las carpetas ya son train/val/test: no se barajan ni se redistribuyen.
            if {grupo.name for grupo in grupos} != set(carpetas):
                raise ValueError(f'{clase.name}: las carpetas deben ser exactamente {carpetas}.')
            distribucion = [(grupo, asignacion[grupo.name]) for grupo in grupos]
        else:
            rng.shuffle(grupos)
            n_val = max(1, round(len(grupos) * .15))
            n_test = max(1, round(len(grupos) * .15))
            n_train = len(grupos) - n_val - n_test
            distribucion = [(grupo, 'train' if i < n_train else ('val' if i < n_train + n_val else 'test'))
                            for i, grupo in enumerate(grupos)]
        for grupo, particion in distribucion:
            fotos = sorted(p for p in grupo.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONES)
            if not fotos:
                raise ValueError(f'Grupo sin imágenes: {grupo}')
            for foto in fotos:
                huella = huella_imagen(foto)  # También comprueba que se puede abrir.
                if huella in vistos:
                    raise ValueError(f'Imagen duplicada: {foto} y {vistos[huella]}. Elimina la copia.')
                vistos[huella] = str(foto)
                relativa = Path(particion) / clase.name / grupo.name / foto.relative_to(grupo)
                plan.append((foto, relativa, clase.name, grupo.name, particion, huella))
    # Solo copia cuando todas las imágenes y etiquetas han sido verificadas.
    destino.mkdir(parents=True)
    for foto, relativa, *_ in plan:
        salida = destino / relativa
        salida.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(foto, salida)
    escribir_csv(destino / 'particiones.csv',
                 ['origen', 'ruta', 'clase', 'grupo', 'particion', 'sha256_pixeles'], plan)
    escribir_json(destino / 'preparacion.json', {'modo': modo, 'carpetas_train_val_test': carpetas,
                                                 'semilla': SEMILLA if modo == 'grupos' else None})
    print(f'Datos preparados: {destino}. Imágenes: {len(plan)}. Modo: {modo}.')
    for clase in clases:
        conteos = {p: sum(fila[2] == clase.name and fila[4] == p for fila in plan)
                   for p in ('train', 'val', 'test')}
        print(f'{clase.name}: {conteos}')


def cargar_particiones(datos):
    # La validación y el test usan el mismo preprocesamiento que la inferencia.
    evaluacion = PESOS.transforms()
    entrenamiento = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225]),
    ])
    conjuntos = {}
    huellas, grupos = {}, {}
    for nombre in ('train', 'val', 'test'):
        carpeta = Path(datos) / nombre
        if not carpeta.is_dir():
            raise ValueError(f'Falta la partición {carpeta}. Ejecuta primero preparar.')
        conjunto = datasets.ImageFolder(carpeta, transform=entrenamiento if nombre == 'train' else evaluacion,
                                       loader=abrir_rgb)
        if len(conjunto.classes) < 2:
            raise ValueError('Se requieren al menos dos clases en todas las particiones.')
        conjuntos[nombre] = conjunto
        if conjunto.class_to_idx != conjuntos['train'].class_to_idx:
            raise ValueError('Train, val y test deben tener exactamente las mismas clases.')
        for ruta, _ in conjunto.samples:
            relativa = Path(ruta).relative_to(carpeta)
            # Si hay subcarpeta de grupo, no puede aparecer en otra partición.
            if len(relativa.parts) > 2:
                grupo = relativa.parts[:2]
                if grupo in grupos and grupos[grupo] != nombre:
                    raise ValueError(f'Fuga de datos: grupo {grupo} en dos particiones.')
                grupos[grupo] = nombre
            huella = huella_imagen(ruta)
            if huella in huellas:
                raise ValueError(f'Imagen duplicada entre los datos: {ruta} y {huellas[huella]}')
            huellas[huella] = ruta
    return conjuntos


def dispositivo():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def crear_red(numero_clases, preentrenada=True):
    # Transferencia: conserva ResNet50 de ImageNet y aprende solo la última capa.
    modelo = resnet50(weights=PESOS if preentrenada else None)
    for parametro in modelo.parameters():
        parametro.requires_grad = False
    modelo.fc = nn.Linear(modelo.fc.in_features, numero_clases)
    return modelo


def cargar_modelo(proyecto):
    ruta = Path(proyecto) / 'modelos' / 'modelo_resnet50.pth'
    if not ruta.is_file():
        raise FileNotFoundError('No hay modelo visual entrenado. Ejecuta: python visual_syd.py entrenar')
    guardado = torch.load(ruta, map_location='cpu', weights_only=True)
    if guardado.get('arquitectura') != 'resnet50' or guardado.get('pesos_base') != PESOS.name:
        raise ValueError('El modelo visual guardado tiene una arquitectura o preprocesamiento incompatible.')
    modelo = crear_red(len(guardado['clases']), preentrenada=False)
    modelo.load_state_dict(guardado['state_dict'])
    modelo.to(dispositivo()).eval()
    return modelo, guardado


def exportar_metricas(reales, predichas, clases, carpeta, filas, metadatos):
    # Macro da el mismo peso a cada clase; weighted pondera por su número de fotos.
    etiquetas = list(range(len(clases)))
    reporte = classification_report(reales, predichas, labels=etiquetas,
                                    target_names=clases, output_dict=True, zero_division=0)
    matriz = confusion_matrix(reales, predichas, labels=etiquetas)
    resumen = {'accuracy': float(accuracy_score(reales, predichas)),
               'precision_macro': reporte['macro avg']['precision'],
               'recall_macro': reporte['macro avg']['recall'],
               'f1_macro': reporte['macro avg']['f1-score'],
               'precision_weighted': reporte['weighted avg']['precision'],
               'recall_weighted': reporte['weighted avg']['recall'],
               'f1_weighted': reporte['weighted avg']['f1-score'],
               'imagenes_test': len(reales), 'clases': clases, **metadatos}
    escribir_json(carpeta / 'metricas.json', resumen)
    escribir_json(carpeta / 'reporte_clasificacion.json', reporte)
    escribir_csv(carpeta / 'metricas_por_clase.csv', ['clase', 'precision', 'recall', 'f1', 'soporte'],
                 [[c, reporte[c]['precision'], reporte[c]['recall'], reporte[c]['f1-score'], reporte[c]['support']]
                  for c in clases])
    escribir_csv(carpeta / 'matriz_confusion.csv', ['real / predicha'] + clases,
                 [[c] + matriz[i].tolist() for i, c in enumerate(clases)])
    escribir_csv(carpeta / 'predicciones_test.csv', ['ruta', 'clase_real', 'clase_predicha', 'probabilidad'], filas)
    # Backend sin ventanas para funcionar también desde consola o un cuaderno.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(max(7, len(clases)), max(6, len(clases) * .8)))
    ConfusionMatrixDisplay(matriz, display_labels=clases).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_xlabel('Clase predicha')
    ax.set_ylabel('Clase real')
    ax.set_title('ResNet50: matriz de confusión en test')
    fig.tight_layout()
    fig.savefig(carpeta / 'matriz_confusion.png', dpi=150)
    plt.close(fig)
    escribir_json(carpeta / 'estado.json', {'estado': 'evaluado', 'metricas': resumen})
    return resumen


def evaluar(proyecto, datos, carpeta, modelo=None, guardado=None):
    # Test se usa para informar resultados, nunca para elegir la mejor época.
    conjuntos = cargar_particiones(datos)
    test = conjuntos['test']
    if modelo is None:
        modelo, guardado = cargar_modelo(proyecto)
    if test.classes != guardado['clases']:
        raise ValueError('Las clases de test no coinciden con las del modelo guardado.')
    # Rechaza imágenes que el checkpoint haya visto en train o validación.
    usadas = set(guardado['huellas_train_val'])
    test_huellas = [huella_imagen(ruta) for ruta, _ in test.samples]
    if usadas.intersection(test_huellas):
        raise ValueError('Fuga de datos: el test contiene imágenes usadas al entrenar/validar este modelo.')
    reales, predichas, filas = [], [], []
    modelo.eval()
    with torch.inference_mode():
        for imagenes, etiquetas in DataLoader(test, batch_size=16, shuffle=False, num_workers=0):
            probabilidades = modelo(imagenes.to(dispositivo())).softmax(dim=1).cpu()
            for etiqueta, probabilidad in zip(etiquetas.tolist(), probabilidades):
                predicha = int(probabilidad.argmax())
                ruta = test.samples[len(reales)][0]
                reales.append(etiqueta)
                predichas.append(predicha)
                filas.append([ruta, test.classes[etiqueta], test.classes[predicha], float(probabilidad[predicha])])
    metadatos = {'modelo_sha256': huella_archivo(Path(proyecto) / 'modelos/modelo_resnet50.pth'),
                 'test_sha256': hashlib.sha256('\n'.join(test_huellas).encode()).hexdigest(),
                 'fecha': datetime.now().isoformat(), 'particion': 'test',
                 'zero_division': 0, 'nota': 'Probabilidades softmax no calibradas; métricas sobre test etiquetado.'}
    return exportar_metricas(reales, predichas, test.classes, carpeta, filas, metadatos)


def entrenar(proyecto, datos, carpeta, epocas=5, lote=16):
    if epocas < 1 or lote < 1:
        raise ValueError('Épocas y lote deben ser positivos.')
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.hub.set_dir(str(Path(proyecto) / 'modelos' / 'cache_torch'))
    conjuntos = cargar_particiones(datos)
    modelo = crear_red(len(conjuntos['train'].classes)).to(dispositivo())
    optimizador = torch.optim.Adam(modelo.fc.parameters(), lr=.001)
    criterio = nn.CrossEntropyLoss()
    cargadores = {nombre: DataLoader(conjuntos[nombre], batch_size=lote,
                                     shuffle=nombre == 'train', num_workers=0)
                  for nombre in ('train', 'val')}
    mejor_perdida, mejor_estado, mejor_epoca = float('inf'), None, 0
    historial = []
    for epoca in range(1, epocas + 1):
        for fase in ('train', 'val'):
            # Mantiene BatchNorm del extractor congelado incluso durante train.
            modelo.eval()
            modelo.fc.train(fase == 'train')
            perdida_total, aciertos = 0.0, 0
            for imagenes, etiquetas in cargadores[fase]:
                imagenes, etiquetas = imagenes.to(dispositivo()), etiquetas.to(dispositivo())
                optimizador.zero_grad()
                with torch.set_grad_enabled(fase == 'train'):
                    salida = modelo(imagenes)
                    perdida = criterio(salida, etiquetas)
                    if fase == 'train':
                        perdida.backward()
                        optimizador.step()
                perdida_total += float(perdida.detach()) * len(etiquetas)
                aciertos += int((salida.argmax(1) == etiquetas).sum())
            promedio = perdida_total / len(conjuntos[fase])
            accuracy = aciertos / len(conjuntos[fase])
            historial.append([epoca, fase, promedio, accuracy])
            print(f'Época {epoca}/{epocas} | {fase}: pérdida={promedio:.4f}, accuracy={accuracy:.4f}', flush=True)
            if fase == 'val' and promedio < mejor_perdida:
                mejor_perdida, mejor_epoca = promedio, epoca
                mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
    guardado = {'arquitectura': 'resnet50', 'pesos_base': PESOS.name,
                'clases': conjuntos['train'].classes, 'state_dict': mejor_estado,
                'mejor_epoca': mejor_epoca, 'perdida_val': mejor_perdida, 'semilla': SEMILLA,
                'fecha': datetime.now().isoformat(), 'torch_version': str(torch.__version__),
                'huellas_train_val': [huella_imagen(ruta) for fase in ('train', 'val')
                                     for ruta, _ in conjuntos[fase].samples]}
    destino = Path(proyecto) / 'modelos/modelo_resnet50.pth'
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix('.tmp')
    torch.save(guardado, temporal)
    temporal.replace(destino)
    escribir_csv(carpeta / 'historial_entrenamiento.csv', ['epoca', 'particion', 'loss', 'accuracy'], historial)
    modelo.load_state_dict(mejor_estado)
    return evaluar(proyecto, datos, carpeta, modelo, guardado)


def iniciar_sesion(proyecto):
    carpeta = nueva_ejecucion(proyecto, 'chatbot')
    sesion = {'carpeta': carpeta, 'modelo': None, 'guardado': None, 'ultima_respuesta': None}
    try:
        modelo, guardado = cargar_modelo(proyecto)
        sesion.update(modelo=modelo, guardado=guardado)
        metricas = evaluar(proyecto, Path(proyecto) / 'datos_visuales', carpeta, modelo, guardado)
        print(f"Evaluación visual: accuracy={metricas['accuracy']:.3f}, F1 macro={metricas['f1_macro']:.3f}")
    except Exception as error:
        # La conversación textual sigue disponible si faltan datos o hay un error visual.
        escribir_json(carpeta / 'estado.json', {'estado': 'no_evaluado', 'motivo': str(error)})
        print(f'Componente visual sin evaluación: {error}')
    print(f'Resultados visuales: {carpeta}')
    return sesion


def procesar_imagen(sesion, ruta):
    if sesion['modelo'] is None:
        return 'Primero entrena el modelo visual: python visual_syd.py entrenar'
    imagen = PESOS.transforms()(abrir_rgb(ruta)).unsqueeze(0).to(dispositivo())
    with torch.inference_mode():
        probabilidades = sesion['modelo'](imagen).softmax(1)[0].cpu()
    orden = probabilidades.argsort(descending=True)[:min(3, len(probabilidades))]
    clases = sesion['guardado']['clases']
    mejores = [{'clase': clases[int(i)], 'probabilidad': float(probabilidades[i])} for i in orden]
    resultado = mejores[0]
    respuesta = (f"La clase más probable es '{resultado['clase']}' "
                 f"(probabilidad estimada: {resultado['probabilidad']:.1%}). "
                 'El modelo solo compara las clases que aprendió; esta cifra no garantiza un acierto.')
    with (sesion['carpeta'] / 'consultas_imagenes.jsonl').open('a', encoding='utf-8') as archivo:
        archivo.write(json.dumps({'ruta': str(ruta), 'predicciones': mejores, 'respuesta': respuesta}, ensure_ascii=False) + '\n')
    sesion['ultima_respuesta'] = respuesta
    return respuesta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('accion', choices=['preparar', 'entrenar', 'evaluar'])
    parser.add_argument('--origen', type=Path, default=PROYECTO / 'imagenes_originales')
    parser.add_argument('--datos', type=Path, default=PROYECTO / 'datos_visuales')
    parser.add_argument('--modo', choices=['grupos', 'particiones'],
                        help='grupos: objetos/sesiones; particiones: separación manual ya realizada')
    parser.add_argument('--carpetas', nargs=3, metavar=('TRAIN', 'VAL', 'TEST'),
                        help='Nombres de las carpetas manuales, en orden entrenamiento, validación, prueba')
    parser.add_argument('--epocas', type=int, default=5)
    parser.add_argument('--lote', type=int, default=16)
    args = parser.parse_args()
    if args.accion == 'preparar':
        if args.modo is None:
            parser.error('Para preparar debes indicar --modo grupos o --modo particiones.')
        preparar_datos(args.origen, args.datos, args.modo, args.carpetas)
        return
    carpeta = nueva_ejecucion(PROYECTO, args.accion)
    try:
        resumen = entrenar(PROYECTO, args.datos, carpeta, args.epocas, args.lote) if args.accion == 'entrenar' else evaluar(PROYECTO, args.datos, carpeta)
        print(json.dumps(resumen, ensure_ascii=False, indent=2))
        print(f'Resultados: {carpeta}')
    except Exception as error:
        escribir_json(carpeta / 'estado.json', {'estado': 'error', 'motivo': str(error)})
        raise


if __name__ == '__main__':
    main()
