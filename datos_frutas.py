"""
Los datasets de fotos para entrenar la red fresco / podrido (entrenar_frescura.py) y los colores
de la piel podrida (entrenar_colores_dano.py): listarlos, dividirlos sin repetir la misma fruta
entre entrenamiento y prueba, y calcular la silueta de cada fruta. Usa OpenCV y NumPy; solo la
búsqueda de fotos casi iguales de los datasets nuevos usa PyTorch (y se guarda en caché).

1. Kaggle "Fruits fresh and rotten for classification" (sriramr): manzana, banano y naranja
   frescas y podridas, casi todas en estudio. Tiene solo 1 511 fotos distintas; las demás son
   copias giradas (15°-75°), espejadas, desplazadas o con ruido de esas mismas fotos, repartidas
   al azar entre train y test (1 310 originales tienen copias en los dos lados). Aquí todas las
   copias de una foto van al mismo lado: 70 % entrenamiento, 15 % validación y 15 % prueba.
Los otros tres (opcionales; se buscan dentro de una carpeta, ver buscar_otros):
2. FruitNet (Kaggle shashwatwork; Meshram y Patil, CC BY-SA 4.0): manzana, banano, naranja y
   lima (limón verde), de buena y mala calidad, con celular, en la mano o sobre el piso.
3. Lemon Quality Dataset (Kaggle yusufemir, CC0): limones amarillos buenos y malos sobre
   cemento, y fotos del cemento vacío (sirven de fondos al entrenar).
4. MangoFruitDDS (Faye et al. 2023, Mendeley Data; Kaggle warcoder): mangos sanos y con
   pudrición o enfermedad (alternaria, antracnosis, moho negro, pudrición del pedúnculo), en la
   versión con el fondo ya quitado (fondo transparente: la silueta sale exacta).
En los nuevos, la misma fruta aparece en varias fotos (ráfagas de FruitNet, el mismo limón o
mango fotografiado otra vez): las fotos casi iguales se juntan en un grupo y cada grupo va
entero a entrenamiento, validación o prueba (agrupar_otros).
"""
import json
import os
import random
import re
from collections import defaultdict
from datetime import datetime
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

FRUTAS = ["apples", "banana", "oranges", "lemon", "mango"]
CLASES = [f"fresh{f}" for f in FRUTAS] + [f"rotten{f}" for f in FRUTAS]      # salidas de la red
CLASES_KAGGLE = ["freshapples", "freshbanana", "freshoranges", "rottenapples", "rottenbanana", "rottenoranges"]
COPIA = re.compile(r"^(rotated_by_-?\d+_|vertical_flip_|translation_|saltandpepper_)")
# copias alineadas con la foto original: se puede usar su silueta (la "vertical_flip" es un espejo izq.-der.)
SILUETA_DE_COPIA = {"": "igual", "saltandpepper_": "igual", "vertical_flip_": "espejo"}

# fuente: (carpeta que se busca, {subcarpeta: clase}, cómo se obtiene la silueta)
OTROS = {
    "fruitnet": ("Processed Images_Fruits", {
        "Good Quality_Fruits/Apple_Good": "freshapples", "Bad Quality_Fruits/Apple_Bad": "rottenapples",
        "Good Quality_Fruits/Banana_Good": "freshbanana", "Bad Quality_Fruits/Banana_Bad": "rottenbanana",
        "Good Quality_Fruits/Orange_Good": "freshoranges", "Bad Quality_Fruits/Orange_Bad": "rottenoranges",
        "Good Quality_Fruits/Lime_Good": "freshlemon", "Bad Quality_Fruits/Lime_Bad": "rottenlemon"},
        None),          # manos y varias frutas por foto: sin silueta (no se cambia el fondo)
    "limones": ("lemon_dataset", {"good_quality": "freshlemon", "bad_quality": "rottenlemon"}, "grabcut"),
    "mango": ("SenMangoFruitDDS_bgremoved", {
        "Healthy": "freshmango", "Alternaria": "rottenmango", "Anthracnose": "rottenmango",
        "Black Mould Rot": "rottenmango", "Stem and Rot": "rottenmango"}, "sin_fondo"),
}
FONDOS_LIMONES = "empty_background"           # fotos del cemento vacío (texturas de fondo)
PARECIDO = [round(u, 2) for u in np.arange(0.90, 0.975, 0.01)]   # umbrales de "foto casi igual" a probar
GRUPO_MAX = 0.05                               # ningún grupo con más del 5 % de las fotos de su carpeta


# ---------------------------------------------------------------- Kaggle (sriramr)
def listar(carpeta):
    """{(clase, foto original): {archivo: ruta}} juntando train y test (la original y sus copias)."""
    grupos = defaultdict(dict)
    for parte in ("train", "test"):
        for c in CLASES_KAGGLE:
            d = os.path.join(carpeta, parte, c)
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    grupos[(c, COPIA.sub("", f))].setdefault(f, os.path.join(d, f))   # sin duplicados
    return grupos


def dividir(grupos, semilla=7, fracciones=(0.70, 0.15)):
    """División por foto original, estratificada por clase."""
    partes = {"entrenamiento": [], "validacion": [], "prueba": []}
    por_clase = defaultdict(list)
    for (c, base) in sorted(grupos):
        por_clase[c].append(base)
    rnd = random.Random(semilla)
    for c, bases in por_clase.items():
        rnd.shuffle(bases)
        n1 = round(len(bases) * fracciones[0])
        n2 = n1 + round(len(bases) * fracciones[1])
        for nombre, sel in (("entrenamiento", bases[:n1]), ("validacion", bases[n1:n2]), ("prueba", bases[n2:])):
            partes[nombre] += [(c, b) for b in sel]
    return partes


def rgb(ruta):
    """Imagen RGB (si trae transparencia, sobre blanco)."""
    im = Image.open(ruta)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return np.asarray(im.convert("RGB"))


def cuadrar(a, relleno):
    """Centra la imagen (o máscara) en un cuadrado, rellenando con `relleno` (como frescura.py)."""
    h, w = a.shape[:2]
    lado = max(h, w)
    out = np.full((lado, lado) + a.shape[2:], relleno, a.dtype)
    y0, x0 = (lado - h) // 2, (lado - w) // 2
    out[y0:y0 + h, x0:x0 + w] = a
    return out


# ---------------------------------------------------------------- siluetas (detector de la página)
def ruta_silueta(carpeta, clase, base):
    return os.path.join(carpeta, clase, os.path.splitext(base)[0] + ".png")


def _silueta(args):
    ruta, destino = args
    import vision                                   # el mismo detector de la página
    img = cv2.cvtColor(rgb(ruta), cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    a, b = H // 4, W // 4                           # margen: la fruta no debe tocar el borde
    m, _ = vision.segmentar(cv2.copyMakeBorder(img, a, a, b, b, cv2.BORDER_REPLICATE), None, 50)
    m = np.zeros((1, 1), np.uint8) if m is None else m[a:a + H, b:b + W]
    if m.size > 1 and not 0.03 <= (m > 0).mean() <= 0.95:
        m = np.zeros((1, 1), np.uint8)              # silueta dudosa: esa foto no se usa
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    cv2.imencode(".png", m)[1].tofile(destino)


def calcular_siluetas(grupos, pares, carpeta):
    """Silueta de cada foto original (se guarda en `carpeta`; las ya calculadas no se repiten)."""
    trabajos = []
    for c, b in pares:
        destino = ruta_silueta(carpeta, c, b)
        if b in grupos[(c, b)] and not os.path.exists(destino):
            trabajos.append((grupos[(c, b)][b], destino))
    if trabajos:
        print(f"Calculando {len(trabajos)} siluetas con el detector de la página…", flush=True)
        with Pool(min(8, os.cpu_count() or 2)) as p:
            p.map(_silueta, trabajos, chunksize=8)


def leer_silueta(ruta):
    if not ruta or not os.path.exists(ruta):
        return None
    m = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_GRAYSCALE)
    return m if m is not None and m.size > 1 else None


# ---------------------------------------------------------------- datasets nuevos
def buscar_otros(base):
    """{fuente: carpeta} de los datasets nuevos que estén (descomprimidos) dentro de `base`."""
    encontrados = {}
    for raiz, dirs, _ in os.walk(base):
        for fuente, (nombre, _, _) in OTROS.items():
            if nombre in dirs and fuente not in encontrados:
                encontrados[fuente] = os.path.join(raiz, nombre)
    return encontrados


def listar_otros(carpetas):
    """Fotos de los datasets nuevos: [{fuente, sub, clase, nombre, ruta}]."""
    fotos = []
    for fuente, raiz in sorted(carpetas.items()):
        for sub, clase in OTROS[fuente][1].items():
            d = os.path.join(raiz, *sub.split("/"))
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    fotos.append({"fuente": fuente, "sub": sub, "clase": clase, "nombre": f, "ruta": os.path.join(d, f)})
    return fotos


def fondos_limones(carpetas):
    """Fotos del cemento vacío del dataset de limones (texturas de fondo para entrenar)."""
    if "limones" not in carpetas:
        return []
    d = os.path.join(carpetas["limones"], FONDOS_LIMONES)
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]


def _momento(nombre):
    """FruitNet: hora de la foto (en segundos) o número de la cámara, para juntar las ráfagas."""
    s = os.path.splitext(nombre)[0]
    m = re.match(r"^(?:IMG_?)?(\d{8})_?(\d{6})(?:_\d+)?$", s)
    if m:
        return "hora", datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
    m = re.match(r"^IMG_(\d+)(?:_\d+)?$", s)
    return ("numero", float(m.group(1))) if m else ("otro", 0.0)


def _componentes(n, pares):
    """Componentes conexas (unión-búsqueda): fotos unidas por pares de 'casi iguales'."""
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i
    for a, b in pares:
        ra, rb = raiz(int(a)), raiz(int(b))
        if ra != rb:
            padre[ra] = rb
    return np.array([raiz(i) for i in range(n)])


def _rasgos(rutas):
    """Rasgos de MobileNetV2 de ImageNet (vector de 1280, normalizado) de cada foto."""
    import torch
    from torchvision import models
    from torchvision.transforms import v2 as T
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    red = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2).features.to(disp).eval()
    tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Resize((224, 224), antialias=True),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    salida = []
    with torch.no_grad():
        for i in range(0, len(rutas), 64):
            x = torch.stack([tf(Image.fromarray(rgb(r))) for r in rutas[i:i + 64]]).to(disp)
            salida.append(torch.nn.functional.normalize(red(x).mean((2, 3)), dim=1).cpu())
    return torch.cat(salida).numpy()


def agrupar_otros(fotos, cache):
    """
    Grupo de cada foto ({ruta: grupo}). Dos fotos van al mismo grupo si son casi iguales para una
    red de ImageNet (similitud coseno ≥ u) o, en FruitNet, si se tomaron seguidas (ráfaga: ≤ 10 s,
    bloques de hasta 12). En cada carpeta se usa el u más bajo (el que más junta) con el que
    ningún grupo pasa del 5 % de las fotos. Se guarda en `cache` (el resultado no cambia).
    """
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            grupos = json.load(f)
        if all(x["ruta"] in grupos for x in fotos):
            return grupos
    print(f"Buscando fotos casi iguales entre {len(fotos)} fotos nuevas…", flush=True)
    rasgos = _rasgos([x["ruta"] for x in fotos])
    por_carpeta = defaultdict(list)
    for i, x in enumerate(fotos):
        por_carpeta[(x["fuente"], x["sub"])].append(i)
    grupos, resumen = {}, {}
    for (fuente, sub), idx in sorted(por_carpeta.items()):
        v = rasgos[idx]
        S = v @ v.T
        np.fill_diagonal(S, -1)
        rafagas = []
        if fuente == "fruitnet":
            orden = sorted(range(len(idx)), key=lambda k: _momento(fotos[idx[k]]["nombre"]))
            seguidas = 0
            for a, b in zip(orden, orden[1:]):
                ta, tb = _momento(fotos[idx[a]]["nombre"]), _momento(fotos[idx[b]]["nombre"])
                junto = ta[0] == tb[0] != "otro" and tb[1] - ta[1] <= (10 if ta[0] == "hora" else 2)
                seguidas = seguidas + 1 if junto and seguidas < 11 else 0
                if seguidas:
                    rafagas.append((a, b))
        for u in PARECIDO:
            lab = _componentes(len(idx), rafagas + list(zip(*np.nonzero(np.triu(S >= u, 1)))))
            if np.bincount(lab).max() <= max(GRUPO_MAX * len(idx), 12):
                break
        for k, i in enumerate(idx):
            grupos[fotos[i]["ruta"]] = f"{fuente}/{sub}/{lab[k]}"
        resumen[f"{fuente}/{sub}"] = {"fotos": len(idx), "grupos": int(len(set(lab))), "parecido": u}
        print(f"  {fuente}/{sub}: {len(idx)} fotos -> {len(set(lab))} grupos (casi iguales: similitud ≥ {u})")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(grupos, f, ensure_ascii=False)
    with open(os.path.splitext(cache)[0] + "_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=1)
    return grupos


def dividir_otros(fotos, grupos, semilla=7, fracciones=(0.70, 0.15)):
    """División por grupos (70 / 15 / 15 % de las fotos), por separado en cada fuente y clase."""
    partes = {"entrenamiento": [], "validacion": [], "prueba": []}
    por = defaultdict(lambda: defaultdict(list))
    for x in fotos:
        por[(x["fuente"], x["clase"])][grupos[x["ruta"]]].append(x)
    for clave in sorted(por):
        gs = sorted(por[clave])
        random.Random(f"{semilla}/{clave[0]}/{clave[1]}").shuffle(gs)
        total, acum = sum(len(por[clave][g]) for g in gs), 0
        for g in gs:
            parte = ("entrenamiento" if acum < fracciones[0] * total else
                     "validacion" if acum < (fracciones[0] + fracciones[1]) * total else "prueba")
            partes[parte] += por[clave][g]
            acum += len(por[clave][g])
    return partes


def silueta_grabcut(bgr):
    """Limón sobre cemento: la piel tiene color (croma alto) y el cemento es gris. La zona de croma
    alto da una primera silueta; GrabCut (modelos de color de fruta y fondo) la completa con la
    parte en sombra y las manchas grises de la piel; el casco convexo cierra los bordes."""
    H, W = bgr.shape[:2]
    s = min(H, W) / 300
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (7, 7), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    croma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    _, m = cv2.threshold(np.clip(croma * 4, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(9 * s) | 1,) * 2)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    casco = np.zeros((H, W), np.uint8)
    cv2.drawContours(casco, [cv2.convexHull(max(cs, key=cv2.contourArea))], -1, 255, -1)
    gc = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    gc[cv2.dilate(casco, np.ones((int(25 * s),) * 2, np.uint8)) > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(casco, np.ones((int(21 * s),) * 2, np.uint8)) > 0] = cv2.GC_FGD
    gc[(cv2.dilate(casco, np.ones((int(61 * s),) * 2, np.uint8)) == 0) & (croma < 12)] = cv2.GC_BGD
    cv2.grabCut(bgr, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    out = np.zeros((H, W), np.uint8)
    cv2.drawContours(out, [cv2.convexHull(max(cs, key=cv2.contourArea))], -1, 255, -1)
    return out if 0.05 <= (out > 0).mean() <= 0.97 else None


def silueta_sin_fondo(ruta, umbral=10):
    """Mango con el fondo ya quitado: la fruta es lo no transparente (canal alfa) o, si la imagen
    no tiene transparencia, lo que no es negro (rellenando huecos)."""
    im = Image.open(ruta)
    if im.mode in ("RGBA", "LA", "P"):
        m = (np.asarray(im.convert("RGBA"))[..., 3] > 127).astype(np.uint8) * 255
    else:
        m = (np.asarray(im.convert("RGB")).max(axis=2) > umbral).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    out = np.zeros(m.shape, np.uint8)
    cv2.drawContours(out, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    return out if 0.05 <= (out > 0).mean() <= 0.97 else None


def ruta_silueta_otra(carpeta, x):
    """Archivo de la silueta de una foto nueva, o None si su fuente no tiene silueta."""
    if OTROS[x["fuente"]][2] is None:
        return None
    return os.path.join(carpeta, x["fuente"], x["sub"], os.path.splitext(x["nombre"])[0] + ".png")


def como_silueta(x):
    """Cómo usar la silueta al entrenar: 'igual', 'sin_fondo' (fondo quitado: se pone blanco) o None."""
    return {"grabcut": "igual", "sin_fondo": "sin_fondo"}.get(OTROS[x["fuente"]][2])


def _silueta_otra(args):
    ruta, metodo, destino = args
    m = silueta_grabcut(cv2.cvtColor(rgb(ruta), cv2.COLOR_RGB2BGR)) if metodo == "grabcut" else silueta_sin_fondo(ruta)
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    cv2.imencode(".png", np.zeros((1, 1), np.uint8) if m is None else m)[1].tofile(destino)


def calcular_siluetas_otras(fotos, carpeta):
    trabajos = [(x["ruta"], OTROS[x["fuente"]][2], ruta_silueta_otra(carpeta, x)) for x in fotos
                if OTROS[x["fuente"]][2] and not os.path.exists(ruta_silueta_otra(carpeta, x))]
    if trabajos:
        print(f"Calculando {len(trabajos)} siluetas de las fotos nuevas…", flush=True)
        with Pool(min(8, os.cpu_count() or 2)) as p:
            p.map(_silueta_otra, trabajos, chunksize=8)
