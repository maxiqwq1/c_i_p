"""
Entrena la red de la FRUTA PARTIDA: ¿está partida? ¿manzana o pera? ¿sana o mala por dentro?

    python datos_corte.py recolectar / descargar / recortar      (las fotos, ver datos_corte.py)
    python entrenar_corte.py                                       (unos minutos con tarjeta NVIDIA)

Resultado: modelo_corte.onnx + modelo_corte.json (los ejecuta OpenCV en la página, sin PyTorch; ver corte.py).

Datos: los recortes etiquetados (corte_etiquetas.json; cada recorte es una fruta de una foto de Wikimedia
Commons u Openverse) y, como fruta ENTERA, fotos de los datasets de frutas del equipo (FruitNet, limón,
mango), si están. Clases: no_partida · manzana · pera · naranja · limon · mango · banano · otra · mala
(la fruta partida sana de cada tipo, otra fruta partida, y cualquier fruta partida mala por dentro).

División: por GRUPO de fotos (la misma variedad o el mismo autor van al mismo lado), para no medir con
fotos casi iguales a las de entrenamiento: 70 % entrenamiento, 15 % validación y 15 % prueba.

Hay pocas fotos reales de fruta partida MALA por dentro. Por eso, al entrenar, a muchas frutas partidas sanas
se les PINTA una podredumbre sintética (manchas cafés de borde irregular, el corazón podrido, el túnel de un
gusano o un golpe) y pasan a ser "mala". También se les simula la OXIDACIÓN (la carne café clara y pareja que sale al
aire), que sigue siendo "sana". La validación y la prueba usan solo fotos reales.

Red: MobileNetV2 preentrenada en ImageNet (transferencia de aprendizaje), última capa de 6 salidas.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from datetime import date

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models
from torchvision.transforms import v2 as T

import datos_corte
from datos_corte import CLASES, FRUTAS

MEDIA = [0.485, 0.456, 0.406]
DESV = [0.229, 0.224, 0.225]
ENTRADA = 224
RAIZ = os.path.dirname(os.path.abspath(__file__))
RUTA_ETIQUETAS = os.path.join(RAIZ, "corte_etiquetas.json")
ENTERAS = [   # fotos de fruta ENTERA del equipo (si existen): más ejemplos de "no partida"
    (os.path.join(datos_corte.ENTRENAMIENTO, "fruitnet", "Processed Images_Fruits", "*", "*", "*.jpg"), 900),
    (os.path.join(datos_corte.ENTRENAMIENTO, "limon_calidad", "lemon_dataset", "*_quality", "*.jpg"), 250),
    (os.path.join(datos_corte.ENTRENAMIENTO, "mango_dds", "MangoFruitDDS", "SenMangoFruitDDS_original", "*", "*.jpg"), 250),
    (os.path.join(RAIZ, "web", "ejemplos", "*.jpg"), 20),
]
# a cualquier fruta partida sana se le puede pintar una podredumbre: pasa a ser "mala"
SANA_A_MALA = {CLASES.index(f): CLASES.index("mala") for f in FRUTAS}


# ---------------------------------------------------------------- podredumbre y oxidación sintéticas
def _ruido(lado, R, escala):
    """Ruido suave (como manchas de tinta): ruido blanco desenfocado y normalizado a 0-1."""
    n = max(4, int(lado / escala))
    r = np.array([[R.random() for _ in range(n)] for _ in range(n)], np.float32)
    r = cv2.resize(r, (lado, lado), interpolation=cv2.INTER_CUBIC)
    return (r - r.min()) / (np.ptp(r) + 1e-6)


def _carne(mascara):
    """La carne: la silueta sin el borde de piel (6-9 % del diámetro)."""
    area = max(int((mascara > 0).sum()), 1)
    k = max(3, int(np.sqrt(4 * area / np.pi) * 0.08)) | 1
    return cv2.erode(mascara, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def pintar_podredumbre(img, mascara, R):
    """Pinta sobre la carne una podredumbre visible (≥ 6 % del corte). Devuelve la imagen o None."""
    carne = _carne(mascara)
    if carne.sum() < 400:
        return None
    lado = img.shape[0]
    ys, xs = np.nonzero(carne)
    cy, cx = ys.mean(), xs.mean()
    diam = np.sqrt(4 * carne.sum() / np.pi)
    yy, xx = np.mgrid[0:lado, 0:lado].astype(np.float32)
    tipo = R.choice(["mancha", "mancha", "corazon", "gusano", "golpe", "varias"])
    if tipo == "gusano":                         # túnel: camino al azar desde el borde hacia el corazón
        forma = np.zeros((lado, lado), np.float32)
        ang = R.uniform(0, 2 * np.pi)
        p = np.array([cx + 0.45 * diam * np.cos(ang), cy + 0.45 * diam * np.sin(ang)])
        dirr = np.array([cx, cy]) - p
        dirr /= np.linalg.norm(dirr) + 1e-6
        grosor = max(2, int(R.uniform(0.04, 0.08) * diam))
        for _ in range(40):
            dirr = dirr + np.array([R.gauss(0, 0.35), R.gauss(0, 0.35)])
            dirr /= np.linalg.norm(dirr) + 1e-6
            q = p + dirr * diam * 0.03
            cv2.line(forma, tuple(int(v) for v in p), tuple(int(v) for v in q), 1.0, grosor)
            p = q
        cv2.circle(forma, tuple(int(v) for v in p), int(grosor * R.uniform(1.5, 3)), 1.0, -1)
        forma = cv2.GaussianBlur(forma, (0, 0), grosor * 0.6)
        forma = np.clip(forma * 2, 0, 1)
    else:
        if tipo == "corazon":
            centros = [(cx + R.gauss(0, 0.05) * diam, cy + R.gauss(0, 0.05) * diam)]
            radios = [R.uniform(0.17, 0.32) * diam]
        elif tipo == "varias":
            centros = [(xs[j], ys[j]) for j in (R.randrange(len(xs)) for _ in range(R.randint(2, 4)))]
            radios = [R.uniform(0.1, 0.2) * diam for _ in centros]
        else:                                    # una mancha (o un golpe, más claro) en cualquier parte
            j = R.randrange(len(xs))
            centros = [(xs[j], ys[j])]
            radios = [R.uniform(0.16, 0.42) * diam]
        forma = np.zeros((lado, lado), np.float32)
        ruido = _ruido(lado, R, R.uniform(6, 14))
        for (px, py), rad in zip(centros, radios):
            d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) / rad
            forma = np.maximum(forma, np.clip(1.25 - d - 0.45 * (ruido - 0.5) * 2, 0, 1))
        forma = cv2.GaussianBlur(forma, (0, 0), max(1.0, 0.02 * diam))
        forma = np.clip(forma * R.uniform(1.5, 3.0), 0, 1)
    forma *= carne
    if forma.sum() < 0.06 * carne.sum():
        return None
    # color de la podredumbre (Lab de OpenCV): CAFÉ, de medio a casi negro; un golpe es café claro.
    # Café = tono entre 50° y 78° en el plano (a*, b*) (más amarillo que rojo), con poca o media saturación.
    ang = np.radians(R.uniform(50, 78))
    if tipo == "golpe":
        L0, croma = R.uniform(105, 150), R.uniform(18, 34)
    else:
        L0 = R.uniform(35, 120)
        croma = R.uniform(8, 18) if L0 < 60 else R.uniform(14, 36)
    a0, b0 = 128 + croma * np.cos(ang), 128 + croma * np.sin(ang)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
    textura = 1 + 0.25 * (_ruido(lado, R, R.uniform(2, 5)) - 0.5)
    destino = np.stack([np.full((lado, lado), L0) * textura, np.full((lado, lado), a0),
                        np.full((lado, lado), b0)], -1)
    # conserva algo de la textura de la carne (el corazón, las semillas) debajo de la mancha
    destino[..., 0] += 0.25 * (lab[..., 0] - lab[..., 0][carne].mean())
    alfa = (forma * R.uniform(0.75, 1.0))[..., None]
    if R.random() < 0.4:                         # borde más oscuro (anillo de la podredumbre)
        anillo = np.clip(forma * (1 - forma) * 4, 0, 1)
        destino[..., 0] -= 25 * anillo
    lab = lab * (1 - alfa) + destino * alfa
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_Lab2BGR)


def oxidar(img, mascara, R):
    """Oxidación al aire: la carne se pone café clara y pareja (sigue siendo SANA)."""
    carne = _carne(mascara).astype(np.float32)
    carne = cv2.GaussianBlur(carne, (0, 0), 3)[..., None]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
    f = R.uniform(0.15, 0.45)
    lab[..., 0:1] -= carne * f * R.uniform(15, 35)
    lab[..., 1:2] += carne * f * R.uniform(4, 12)
    lab[..., 2:3] += carne * f * R.uniform(8, 20)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_Lab2BGR)


# ---------------------------------------------------------------- fondos al azar
def fondo_al_azar(lado, R, texturas):
    rng = np.random.default_rng(R.getrandbits(32))
    def color():
        return np.array([R.randint(0, 255) for _ in range(3)], np.float32) * R.uniform(0.35, 1.0)
    t = R.random()
    if t < 0.3:
        f = np.ones((lado, lado, 3), np.float32) * color()
    elif t < 0.5:
        a = R.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:lado, 0:lado] / lado
        u = np.cos(a) * xx + np.sin(a) * yy
        u = (u - u.min()) / (np.ptp(u) + 1e-6)
        c1, c2 = color(), color()
        f = c1 + u[..., None] * (c2 - c1)
    elif t < 0.75 or not texturas:
        a, periodo = R.uniform(0, np.pi), R.uniform(0.02, 0.3) * lado
        yy, xx = np.mgrid[0:lado, 0:lado].astype(np.float32)
        u = np.cos(a) * xx + np.sin(a) * yy + rng.normal(0, 1, lado).cumsum()[None, :] * R.uniform(0, 0.5)
        v = 0.5 + 0.5 * np.sin(2 * np.pi * u / periodo + R.uniform(0, 6.3))
        c1, c2 = color(), color()
        f = c1 + v[..., None] * (c2 - c1)
    else:                                         # textura real: una esquina de otro recorte
        im = cv2.imread(R.choice(texturas)).astype(np.float32)
        h, w = im.shape[:2]
        s = int(min(h, w) * R.uniform(0.15, 0.25))
        y0, x0 = R.choice([0, h - s]), R.choice([0, w - s])
        f = cv2.resize(im[y0:y0 + s, x0:x0 + s], (lado, lado), interpolation=cv2.INTER_LINEAR)
    f = f + rng.normal(0, R.uniform(1, 9), f.shape)
    return np.clip(f, 0, 255)


def cambiar_fondo(img, m, R, texturas):
    lado = img.shape[0]
    f = fondo_al_azar(lado, R, texturas)
    if R.random() < 0.5:
        k = max(3, int(lado * 0.08)) | 1
        dx, dy = (int(R.uniform(-0.06, 0.06) * lado) for _ in range(2))
        s = cv2.GaussianBlur(np.roll(np.roll(m, dy, 0), dx, 1).astype(np.float32) / 255, (k, k), 0)
        f = f * (1 - R.uniform(0.2, 0.5) * s[..., None])
    alfa = cv2.GaussianBlur(m.astype(np.float32) / 255, (5, 5), 0)[..., None]
    return np.clip(img * alfa + f * (1 - alfa), 0, 255).astype(np.uint8)


def camara_web(img, R):
    """Como una cámara web: menos resolución, ruido, tinte de la luz."""
    if R.random() < 0.4:
        s = R.uniform(0.25, 0.6)
        lado = img.shape[0]
        img = cv2.resize(cv2.resize(img, (max(16, int(lado * s)),) * 2, interpolation=cv2.INTER_AREA),
                         (lado, lado), interpolation=cv2.INTER_LINEAR)
    if R.random() < 0.5:                          # tinte de la luz (cálida o fría)
        g = np.array([R.uniform(0.85, 1.15) for _ in range(3)], np.float32)
        img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
    if R.random() < 0.3:
        img = np.clip(img.astype(np.float32) + np.random.default_rng(R.getrandbits(32)).normal(0, R.uniform(2, 8),
                      img.shape), 0, 255).astype(np.uint8)
    return img


# ---------------------------------------------------------------- dataset
class Recortes(Dataset):
    """items: (ruta de la imagen, clase, ruta de la silueta o None). aumentar=False: tal cual (validación)."""

    def __init__(self, items, transform, aumentar=False, texturas=(), p_podrir=0.4, p_fondo=0.5):
        self.items, self.transform, self.aumentar = items, transform, aumentar
        self.texturas, self.p_podrir, self.p_fondo = list(texturas), p_podrir, p_fondo

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ruta, y, sil = self.items[i]
        img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
        if img.shape[0] != img.shape[1] or img.shape[0] != datos_corte.LADO_RECORTE:
            img = cv2.resize(datos_corte.cuadro(img, (0, 0, img.shape[1], img.shape[0]), margen=0),
                             (datos_corte.LADO_RECORTE,) * 2, interpolation=cv2.INTER_AREA)
        if self.aumentar:
            R = random
            m = cv2.imdecode(np.fromfile(sil, np.uint8), cv2.IMREAD_GRAYSCALE) if sil else None
            if m is not None and y in SANA_A_MALA and R.random() < self.p_podrir:
                pintada = pintar_podredumbre(img, m, R)
                if pintada is not None:
                    img, y = pintada, SANA_A_MALA[y]
            elif m is not None and y in SANA_A_MALA and R.random() < 0.2:
                img = oxidar(img, m, R)
            if m is not None and R.random() < self.p_fondo:
                img = cambiar_fondo(img, m, R, self.texturas)
            img = camara_web(img, R)
        return self.transform(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))), y


def transformaciones():
    normal = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEDIA, DESV)]
    entrenar = T.Compose([
        T.RandomRotation(180, fill=255),                    # la fruta partida puede estar en cualquier ángulo
        T.RandomResizedCrop(ENTRADA, scale=(0.65, 1.0), ratio=(0.85, 1.18), antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        T.RandomApply([T.JPEG((35, 95))], p=0.4),
        *normal,
    ])
    evaluar = T.Compose([T.Resize((ENTRADA, ENTRADA), antialias=True), *normal])
    return entrenar, evaluar


# ---------------------------------------------------------------- datos: etiquetas, enteras y división
def grupo_de(m):
    """Fotos casi iguales van juntas: misma variedad (Commons) o mismo autor (Flickr)."""
    if m["fuente"] == "commons":
        t = m["titulo"]
        t = re.sub(r"^Cross section of ", "", t)
        t = re.sub(r"( jm\d+.*| \(acc\..*|, National Fruit Collection.*|\.\w+$)", "", t)
        t = re.sub(r"\(.*?\)|\d+", "", t).strip().lower()
        return "c:" + t
    return "o:" + (m.get("autor") or m["id"]).lower()


def silueta_de(img_ruta, destino):
    """Silueta de un recorte que no la tiene (los del detector OWLv2): el detector de la página sobre el
    recorte. Se guarda en `destino`; None si no sale una silueta creíble (20-92 % del cuadro)."""
    import vision
    if os.path.exists(destino):
        m = cv2.imdecode(np.fromfile(destino, np.uint8), cv2.IMREAD_GRAYSCALE)
        return destino if m is not None and m.any() else None
    img = cv2.imdecode(np.fromfile(img_ruta, np.uint8), cv2.IMREAD_COLOR)
    a = img.shape[0] // 4
    m, c = vision.segmentar(cv2.copyMakeBorder(img, a, a, a, a, cv2.BORDER_REPLICATE), None, 50)
    m = np.zeros(img.shape[:2], np.uint8) if m is None else m[a:-a, a:-a]
    if not 0.2 <= (m > 0).mean() <= 0.92:
        m = np.zeros(img.shape[:2], np.uint8)
    cv2.imencode(".png", m)[1].tofile(destino)
    return destino if m.any() else None


def cargar_items(trabajo):
    with open(RUTA_ETIQUETAS, encoding="utf-8") as f:
        etiquetas = json.load(f)["recortes"]
    man = {m["id"]: m for m in datos_corte.cargar_manifiesto()}
    carpeta_sil = os.path.join(trabajo, "siluetas")
    os.makedirs(carpeta_sil, exist_ok=True)
    items = []                                     # (ruta, clase, silueta, grupo)
    for rid, e in etiquetas.items():
        if e["clase"] not in CLASES:
            continue
        foto = rid.rsplit("_", 1)[0]
        img = datos_corte.ruta("recortes", rid + ".jpg")
        sil = datos_corte.ruta("recortes", rid + ".png")
        if not os.path.exists(img):
            continue
        if not os.path.exists(sil):
            # sin silueta: se calcula (hace falta para pintar podredumbre y cambiar el fondo)
            sil = silueta_de(img, os.path.join(carpeta_sil, rid + ".png")) if e["clase"] != "no_partida" else None
        items.append((img, CLASES.index(e["clase"]), sil, grupo_de(man[foto]) if foto in man else foto))
    # fruta entera de los datasets del equipo (recortada con el mismo detector de la página)
    carpeta = os.path.join(trabajo, "enteras")
    os.makedirs(carpeta, exist_ok=True)
    rnd = random.Random(5)
    import vision
    for patron, maximo in ENTERAS:
        rutas = sorted(glob.glob(patron))
        for r in rnd.sample(rutas, min(maximo, len(rutas))):
            destino = os.path.join(carpeta, hashlib.md5(r.encode()).hexdigest()[:12] + ".jpg")
            if not os.path.exists(destino):
                img = cv2.imdecode(np.fromfile(r, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                H, W = img.shape[:2]
                a, b = H // 4, W // 4
                m, c = vision.segmentar(cv2.copyMakeBorder(img, a, a, b, b, cv2.BORDER_REPLICATE), None, 50)
                if c is not None:
                    x, y, w, h = cv2.boundingRect(c)
                    cuadro = datos_corte.cuadro(img, (x - b, y - a, w, h))
                else:
                    cuadro = datos_corte.cuadro(img, (0, 0, W, H), margen=0)
                cv2.imencode(".jpg", cv2.resize(cuadro, (datos_corte.LADO_RECORTE,) * 2,
                                                interpolation=cv2.INTER_AREA))[1].tofile(destino)
            # fotos tomadas en el mismo minuto (ráfagas casi iguales) van al mismo grupo
            nombre = re.sub(r"\d{2}(\.\w+)$", "", os.path.basename(r))
            items.append((destino, 0, None, "e:" + os.path.basename(os.path.dirname(r)) + "/" + nombre))
    items += rodajas_zenodo(trabajo)                     # pardeamiento interno real (si está el dataset)
    return items


ZENODO = os.path.join(datos_corte.ENTRENAMIENTO, "manzanas_rodajas")


def rodajas_zenodo(trabajo, carpeta=ZENODO):
    """
    Pardeamiento INTERNO real: rodajas de 120 manzanas 'Kanzi' guardadas 8 meses (Schut, Trull y Couvée, 2023,
    Zenodo doi:10.5281/zenodo.8167285, CC BY 4.0), con un puntaje visual de pardeamiento por manzana (1-10).
    El puntaje es por manzana: se usan las rodajas del medio (las de los extremos pueden no mostrarlo).
      puntaje ≥ 5: mala (todas las del medio) · puntaje 4: mala (las 2 centrales) · ≤ 2: manzana sana (2 centrales)
    Cada manzana es un grupo (todas sus rodajas van al mismo lado de la división).
    """
    import csv
    ruta_csv = os.path.join(carpeta, "browning_scores.csv")
    if not os.path.exists(ruta_csv):
        return []
    with open(ruta_csv, encoding="utf-8-sig") as f:
        puntajes = {int(r["Apple nr"]): float(r["Visual browning score"]) for r in csv.DictReader(f)
                    if r["Visual browning score"].strip()}
    destino = os.path.join(trabajo, "zenodo")
    os.makedirs(destino, exist_ok=True)
    items = []
    for n, p in sorted(puntajes.items()):
        if 2 < p < 4:
            continue
        fotos = sorted(glob.glob(os.path.join(carpeta, "slice_photos_crop", str(n), "*.png")),
                       key=lambda r: int(re.search(r"slice_(\d+)", r).group(1)))
        if len(fotos) < 4:
            continue
        medio = fotos[len(fotos) // 4: len(fotos) - len(fotos) // 4]
        if p >= 5:
            elegidas = medio
        else:
            c = len(medio) // 2
            elegidas = medio[max(c - 1, 0):c + 1]
        clase = CLASES.index("mala") if p >= 4 else CLASES.index("manzana")
        for r in elegidas:
            salida = os.path.join(destino, f"z{n}_{os.path.basename(r)[:-4]}.jpg")
            if not os.path.exists(salida):
                img = cv2.imdecode(np.fromfile(r, np.uint8), cv2.IMREAD_COLOR)
                H, W = img.shape[:2]
                cuadro = datos_corte.cuadro(img, (0, 0, W, H), margen=0.02)
                cv2.imencode(".jpg", cv2.resize(cuadro, (datos_corte.LADO_RECORTE,) * 2,
                                                interpolation=cv2.INTER_AREA))[1].tofile(salida)
            items.append((salida, clase, silueta_de(salida, salida[:-4] + ".png"), f"z:{n}"))
    return items


def dividir(items, semilla=3, fr=(0.70, 0.15)):
    por_grupo = defaultdict(list)
    for it in items:
        por_grupo[it[3]].append(it)
    # estratificado por la clase "más rara" de cada grupo (para que haya peras y malas en los tres lados)
    rareza = Counter(it[1] for it in items)
    por_clase = defaultdict(list)
    for g, its in sorted(por_grupo.items()):
        por_clase[min((it[1] for it in its), key=lambda c: rareza[c])].append(g)
    rnd = random.Random(semilla)
    partes = {"entrenamiento": [], "validacion": [], "prueba": []}
    for c, grupos in sorted(por_clase.items()):
        rnd.shuffle(grupos)
        n = sum(len(por_grupo[g]) for g in grupos)
        acum = 0
        for g in grupos:
            parte = ("entrenamiento" if acum < fr[0] * n else "validacion" if acum < (fr[0] + fr[1]) * n
                     else "prueba")
            partes[parte] += por_grupo[g]
            acum += len(por_grupo[g])
    return partes


# ---------------------------------------------------------------- modelo, métricas
def crear_modelo():
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASES))
    return m


@torch.no_grad()
def predecir(modelo, cargador, disp):
    modelo.eval()
    probs, ys = [], []
    for x, y in cargador:
        with torch.autocast(disp.type, enabled=disp.type == "cuda"):
            p = modelo(x.to(disp, non_blocking=True)).float().softmax(1)
        probs.append(p.cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def metricas(p, y):
    """Las tres preguntas: ¿partida? ¿qué fruta? ¿mala por dentro? (y la matriz de confusión)."""
    pred = p.argmax(1)
    i_mala = CLASES.index("mala")
    fr = np.array([CLASES.index(f) for f in FRUTAS])
    partida_p = (1 - p[:, 0]) >= 0.5
    partida_y = y != 0
    es_fruta = np.isin(y, fr)
    fruta_pred = fr[p[:, fr].argmax(1)]
    p_mala = p[:, i_mala] / np.maximum(1 - p[:, 0], 1e-9)
    matriz = np.zeros((len(CLASES), len(CLASES)), int)
    for a, b in zip(y, pred):
        matriz[a, b] += 1
    frac = lambda v: float(v.mean()) if v.size else None
    return {"exactitud_9_clases": frac(pred == y),
            "partida_bien": frac(partida_p == partida_y),
            "enteras_como_partidas": frac(partida_p[~partida_y]),
            "partidas_detectadas": frac(partida_p[partida_y]),
            "fruta_bien": frac(fruta_pred[es_fruta] == y[es_fruta]),
            "por_fruta": {f: frac(fruta_pred[y == CLASES.index(f)] == CLASES.index(f)) for f in FRUTAS},
            "malas_detectadas": frac(p_mala[y == i_mala] >= 0.5),
            "sanas_bien": frac(p_mala[es_fruta] < 0.5),
            "n": int(len(y)), "n_por_clase": {c: int((y == i).sum()) for i, c in enumerate(CLASES)},
            "matriz": matriz.tolist()}


def texto_metricas(m):
    f = lambda v: "—" if v is None else f"{100 * v:.1f} %"
    return (f"9 clases {f(m['exactitud_9_clases'])} · ¿partida? {f(m['partida_bien'])} "
            f"(enteras como partidas {f(m['enteras_como_partidas'])}) · fruta {f(m['fruta_bien'])} · "
            f"malas detectadas {f(m['malas_detectadas'])} · sanas bien {f(m['sanas_bien'])}")


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epocas", type=int, default=14)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--solo-evaluar", action="store_true", help="no entrena: mide y exporta mejor.pt")
    ap.add_argument("--trabajo", default=os.path.join(datos_corte.DATOS, "entrenamiento"))
    a = ap.parse_args()
    torch.manual_seed(7)
    random.seed(7)
    os.makedirs(a.trabajo, exist_ok=True)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", torch.cuda.get_device_name(0) if disp.type == "cuda" else "CPU (lento)")

    items = cargar_items(a.trabajo)
    partes = dividir(items)
    for k, v in partes.items():
        print(f"{k}: {len(v)} recortes · " + ", ".join(f"{c} {n}" for c, n in
              sorted(Counter(CLASES[it[1]] for it in v).items())))
    with open(os.path.join(a.trabajo, "division.json"), "w", encoding="utf-8") as f:
        json.dump({k: [(os.path.basename(it[0]), CLASES[it[1]], it[3]) for it in v] for k, v in partes.items()},
                  f, ensure_ascii=False, indent=0)

    tr, ev = transformaciones()
    sin_grupo = lambda v: [it[:3] for it in v]
    texturas = [it[0] for it in partes["entrenamiento"] if it[1] == 0][:400]
    ds_tr = Recortes(sin_grupo(partes["entrenamiento"]), tr, aumentar=True, texturas=texturas)
    ds_va = Recortes(sin_grupo(partes["validacion"]), ev)
    ds_pr = Recortes(sin_grupo(partes["prueba"]), ev)

    modelo = crear_modelo().to(disp)
    ruta_mejor = os.path.join(a.trabajo, "mejor.pt")
    if not a.solo_evaluar:
        entrenar(modelo, disp, a, ds_tr, ds_va, ruta_mejor)
    modelo.load_state_dict(torch.load(ruta_mejor, map_location=disp))
    res = {}
    for nombre, ds in (("validacion", ds_va), ("prueba", ds_pr)):
        p, y = predecir(modelo, DataLoader(ds, 128, num_workers=2), disp)
        res[nombre] = metricas(p, y)
        np.savez(os.path.join(a.trabajo, f"pred_{nombre}.npz"), p=p, y=y,
                 rutas=np.array([it[0] for it in ds.items]))
        print(f"{nombre}: {texto_metricas(res[nombre])} (n={res[nombre]['n']})", flush=True)
    exportar(modelo, {
        "descripcion": "Red de la fruta partida (MobileNetV2, transferencia de aprendizaje): ¿partida? "
                       "¿qué fruta (las del simulador)? ¿sana o mala por dentro?",
        "datos": "Recortes de fotos de licencia libre de Wikimedia Commons y Openverse (corte_fuentes.json) y "
                 "fotos de fruta entera (FruitNet, limón, mango); podredumbre sintética al entrenar",
        "clases": CLASES, "entrada": ENTRADA, "media": MEDIA, "desv": DESV, "relleno": [255, 255, 255],
        "division": {k: dict(Counter(CLASES[it[1]] for it in v)) for k, v in partes.items()},
        "epocas": a.epocas, "fecha": date.today().isoformat(), "resultados": res,
    })


def entrenar(modelo, disp, a, ds_tr, ds_va, ruta_mejor):
    # muestreo balanceado: cada clase pesa según 1/√(cantidad) (las raras se ven más seguido)
    cuenta = Counter(y for _, y, _ in ds_tr.items)
    pesos = [1 / np.sqrt(cuenta[y]) for _, y, _ in ds_tr.items]
    muestreo = WeightedRandomSampler(pesos, num_samples=len(pesos), replacement=True)
    lectores = min(6, os.cpu_count() or 2)
    c_tr = DataLoader(ds_tr, a.lote, sampler=muestreo, drop_last=True, num_workers=lectores,
                      pin_memory=disp.type == "cuda", persistent_workers=True)
    c_va = DataLoader(ds_va, 128, num_workers=2)
    opt = torch.optim.AdamW(modelo.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, total_steps=a.epocas * len(c_tr), pct_start=0.15)
    escala = torch.amp.GradScaler(enabled=disp.type == "cuda")
    perdida = nn.CrossEntropyLoss(label_smoothing=0.1)
    mejor = -1.0
    for ep in range(1, a.epocas + 1):
        modelo.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in c_tr:
            x, y = x.to(disp, non_blocking=True), y.to(disp, non_blocking=True)
            with torch.autocast(disp.type, enabled=disp.type == "cuda"):
                l = perdida(modelo(x), y)
            opt.zero_grad(set_to_none=True)
            escala.scale(l).backward()
            escala.step(opt)
            escala.update()
            sched.step()
            total += l.item() * len(y)
            n += len(y)
        m = metricas(*predecir(modelo, c_va, disp))
        print(f"época {ep:2d}  pérdida {total / n:.3f}  validación: {texto_metricas(m)}  ({time.time() - t0:.0f} s)",
              flush=True)
        v = lambda k: m[k] if m[k] is not None else 0.0
        nota = v("partida_bien") + v("fruta_bien") + 0.5 * (v("malas_detectadas") + v("sanas_bien"))
        if nota > mejor:
            mejor = nota
            torch.save(modelo.state_dict(), ruta_mejor)
    del c_tr, c_va


def exportar(modelo, info):
    modelo = modelo.float().cpu().eval()
    salida = os.path.join(RAIZ, "modelo_corte.onnx")
    torch.onnx.export(modelo, torch.zeros(1, 3, ENTRADA, ENTRADA), salida, input_names=["imagen"],
                      output_names=["logits"], opset_version=13, dynamo=False)
    with open(os.path.join(RAIZ, "modelo_corte.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print("Guardado:", salida, f"({os.path.getsize(salida) / 1e6:.1f} MB) y modelo_corte.json")


if __name__ == "__main__":
    main()
