"""
Aprende qué COLORES de piel indican podredumbre (manzana, banano, naranja y limón), a partir de
fotos de frutas frescas y podridas: manzana, banano y naranja del dataset de Kaggle "Fruits fresh
and rotten for classification"; limón del Lemon Quality Dataset (ver datos_frutas.py). FruitNet
no se usa aquí: sus fotos (en la mano, varias frutas) no tienen una silueta confiable de la piel.
El mango no tiene tabla (ver SIN_TABLA): su daño son las manchas oscuras.

    python entrenar_colores_dano.py "C:\\...\\dataset\\dataset" --otros "C:\\...\\Entrenamiento"

Las mismas carpetas que entrenar_frescura.py (y la misma división). Si falta alguno de los
datasets, las frutas que no se pueden calcular se copian del colores_dano.json actual.

Resultado: colores_dano.json, que usa vision.detectar_danos (solo OpenCV y NumPy; no hace falta PyTorch).

Por qué: el daño se medía solo como manchas MUCHO más oscuras que la luz local. La piel podrida
café claro y agrietada, el moho blanco o verde, o el café parejo de un banano pasado no son más
oscuros que la luz: quedaban fuera del área dañada (una manzana con media piel podrida daba 2 %).

Cómo:
1. Silueta de cada foto original (detector de la página; en los limones sobre cemento, GrabCut;
   en los mangos, la versión con el fondo quitado); se toma el interior de la piel
   (sin el borde) y se corrige el color de la luz igual que en la página (vision.balance_blancos).
2. Para cada fruta se cuenta cuántas veces aparece cada color (espacio Lab, en 8 × 32 × 32 casillas)
   en la piel de las frutas FRESCAS y en la de las PODRIDAS (cada foto pesa lo mismo), y se suaviza.
3. Razón de verosimilitud: r(color) = ln( P(color | podrida) / P(color | fresca) ). Un color es
   "de podrido" si r > umbral: aparece mucho más en la piel podrida que en la sana.
4. Dos umbrales (teorema de Bayes: lo que ya se sabe de la fruta cambia cuánto pesa un color dudoso):
   - si la red la ve PODRIDA (o duda): UMBRAL_PODRIDA = 1.2, elegido mirando fotos de prueba: con
     él la zona marcada coincide con lo podrido sin tomar la piel sana (más bajo, empieza a tomarla);
   - umbral_fresca (solo si no hay red neuronal; si la red ve la fruta fresca, el color no cuenta,
     ver frescura.py): se elige con las fotos de VALIDACIÓN, el menor con el que casi ninguna fruta
     fresca (≤ 2 %) llega a 5 % de piel "podrida".
   Se mide con las fotos de PRUEBA.
"""
import argparse
import json
import os
from datetime import date
from multiprocessing import Pool

import cv2
import numpy as np

from datos_frutas import (agrupar_otros, buscar_otros, calcular_siluetas, calcular_siluetas_otras, dividir,
                          dividir_otros, leer_silueta, listar, listar_otros, rgb, ruta_silueta, ruta_silueta_otra)

RAIZ = os.path.dirname(os.path.abspath(__file__))
BINS = (8, 32, 32)                      # casillas de L, a y b (Lab de OpenCV, 0-255)
FRUTAS = ("apples", "banana", "oranges", "lemon", "mango")
DESCARTE = {"apples": 15, "banana": 25, "oranges": 15, "lemon": 15, "mango": 15}    # % de daño de descarte (productos.py)
UMBRALES = [round(x, 1) for x in np.arange(1.2, 3.01, 0.1)]
# Frutas en las que solo cuentan los colores APAGADOS (croma menor que la mediana de la piel sana):
# en el dataset de limones los malos además son más maduros (amarillo más intenso), y la razón marcaba
# como "podrido" el amarillo vivo de un limón sano de estudio. Una mancha de podrido o moho es más
# apagada (café, gris) que la piel sana, así que los colores más vivos que ella no cuentan.
SOLO_APAGADOS = {"lemon"}
# Frutas sin tabla: el dataset no separa bien "podrido" de otras diferencias de color
SIN_TABLA = {"mango": "en MangoFruitDDS los mangos sanos son de otra variedad y madurez (verdes o rojos, fotos de "
                      "catálogo) que los enfermos (amarillos maduros): el color separa la variedad, no lo podrido "
                      "(con el umbral 1.2 un mango maduro sano saldría con más de la mitad 'podrida')"}
UMBRAL_PODRIDA = 1.2


def interior(m):
    """La piel sin el borde, igual que vision.detectar_danos."""
    area = cv2.countNonZero(m)
    k = max(3, int(0.08 * np.sqrt(4 * area / np.pi)))
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def casillas(lab):
    nl, na, nb = BINS
    return ((lab[:, 0].astype(np.int32) * nl // 256) * na * nb + (lab[:, 1].astype(np.int32) * na // 256) * nb
            + lab[:, 2].astype(np.int32) * nb // 256)


def _piel(args):
    """Casillas de color de la piel de una foto (muestra de hasta 20 000 píxeles)."""
    ruta, silueta = args
    import vision
    m = leer_silueta(silueta)
    img = cv2.cvtColor(rgb(ruta), cv2.COLOR_RGB2BGR)
    if m is None or m.shape != img.shape[:2]:
        return None
    m = (m > 0).astype(np.uint8) * 255
    color = vision.balance_blancos(img, m)             # como en la página
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2Lab)[interior(m)]
    if len(lab) < 200:
        return None
    return casillas(lab[::max(1, len(lab) // 20000)])


def suavizar(h, s=1.0):
    """Suavizado gaussiano separable en las 3 dimensiones de casillas."""
    x = np.arange(-3, 4)
    k = np.exp(-x ** 2 / (2 * s * s))
    k /= k.sum()
    h = h.reshape(BINS)
    for eje in range(3):
        h = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), eje, h)
    return h.ravel()


def croma_casillas():
    """Croma (distancia al gris en a, b) del centro de cada casilla de color."""
    nl, na, nb = BINS
    _, ia, ib = np.unravel_index(np.arange(nl * na * nb), BINS)
    return np.hypot((ia + 0.5) * 256 / na - 128, (ib + 0.5) * 256 / nb - 128)


def razon(pieles, clases):
    """ln P(color|podrida)/P(color|fresca), con cada foto pesando lo mismo."""
    h = {"fresh": np.zeros(np.prod(BINS)), "rotten": np.zeros(np.prod(BINS))}
    for idx, c in zip(pieles, clases):
        cuenta = np.bincount(idx, minlength=np.prod(BINS)).astype(np.float64)
        h["fresh" if c.startswith("fresh") else "rotten"] += cuenta / cuenta.sum()
    p = {k: suavizar(v) for k, v in h.items()}
    p = {k: v / max(v.sum(), 1e-9) for k, v in p.items()}
    return np.log((p["rotten"] + 1e-6) / (p["fresh"] + 1e-6))


def porcentajes(pieles, clases, r, umbral):
    fres, podr = [], []
    for idx, c in zip(pieles, clases):
        (fres if c.startswith("fresh") else podr).append(100 * float((r[idx] > umbral).mean()))
    return np.array(fres), np.array(podr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", nargs="?", help="dataset de Kaggle: carpeta con train/ y test/ (6 subcarpetas cada una)")
    ap.add_argument("--otros", help="carpeta con Lemon Quality Dataset y MangoFruitDDS descomprimidos")
    ap.add_argument("--trabajo", default=os.path.join(RAIZ, "entrenamiento_frescura"),
                    help="carpeta con las siluetas (la misma de entrenar_frescura.py; no se sube a GitHub)")
    a = ap.parse_args()
    trabajos = {"entrenamiento": [], "validacion": [], "prueba": []}      # (clase, ruta, silueta)
    fuentes = []
    if a.dataset:
        grupos = listar(a.dataset)
        partes = dividir(grupos)
        carpeta = os.path.join(a.trabajo, "siluetas")
        calcular_siluetas(grupos, [x for v in partes.values() for x in v], carpeta)
        for parte, pares in partes.items():
            trabajos[parte] += [(c, grupos[(c, b)][b], ruta_silueta(carpeta, c, b)) for c, b in pares]
        fuentes.append("Fruits fresh and rotten for classification (Kaggle: sriramr/fruits-fresh-and-rotten-for-classification)")
    otros = {k: v for k, v in (buscar_otros(a.otros) if a.otros else {}).items()
             if k != "fruitnet" and not (k == "mango" and "mango" in SIN_TABLA)}
    fotos = listar_otros(otros)
    if fotos:
        # la misma división que la red (los grupos se leen de la caché de entrenar_frescura.py)
        partes_otros = dividir_otros(fotos, agrupar_otros(fotos, os.path.join(a.trabajo, "grupos_otros.json")))
        carpeta_otras = os.path.join(a.trabajo, "siluetas_otras")
        calcular_siluetas_otras(fotos, carpeta_otras)
        for parte, xs in partes_otros.items():
            trabajos[parte] += [(x["clase"], x["ruta"], ruta_silueta_otra(carpeta_otras, x)) for x in xs]
        fuentes += [{"limones": "Lemon Quality Dataset (Kaggle: yusufemir/lemon-quality-dataset)",
                     "mango": "MangoFruitDDS (Faye et al. 2023, Mendeley Data; Kaggle: warcoder/mangofruitdds)"}[k]
                    for k in otros]

    datos = {}
    for parte, ts in trabajos.items():
        with Pool(min(8, os.cpu_count() or 2)) as p:
            pieles = p.map(_piel, [(r, s) for _, r, s in ts], chunksize=8)
        datos[parte] = [(c, idx) for (c, _, _), idx in zip(ts, pieles) if idx is not None]
        print(f"{parte}: {len(datos[parte])} fotos con silueta", flush=True)

    try:
        with open(os.path.join(RAIZ, "colores_dano.json"), encoding="utf-8") as f:
            anterior = json.load(f)
    except (OSError, ValueError):
        anterior = {"frutas": {}}
    salida = {"descripcion": "Colores de piel podrida (razón de verosimilitud podrida/fresca en Lab)",
              "dataset": "; ".join(fuentes), "bins_lab": list(BINS), "fecha": date.today().isoformat(), "frutas": {}}
    for fruta in FRUTAS:
        sel = {k: [(c, i) for c, i in v if c.endswith(fruta)] for k, v in datos.items()}
        if fruta in SIN_TABLA:
            print(f"{fruta:8s} sin tabla: {SIN_TABLA[fruta]}")
            continue
        if not sel["entrenamiento"]:
            if fruta in anterior["frutas"]:
                salida["frutas"][fruta] = anterior["frutas"][fruta]
                print(f"{fruta:8s} sin fotos: se conserva la tabla anterior")
            continue
        r = razon([i for _, i in sel["entrenamiento"]], [c for c, _ in sel["entrenamiento"]])
        if fruta in SOLO_APAGADOS:
            croma = croma_casillas()
            sana = np.concatenate([i for c, i in sel["entrenamiento"] if c.startswith("fresh")])
            limite = float(np.median(croma[sana]))
            r = np.where(croma >= limite, np.minimum(r, 0.0), r)
            print(f"{fruta:8s} solo colores apagados: croma < {limite:.0f} (mediana de la piel sana)")
        val = ([i for _, i in sel["validacion"]], [c for c, _ in sel["validacion"]])
        umbral = UMBRALES[-1]
        for u in UMBRALES:                               # el menor que casi no marca frutas frescas
            f, _ = porcentajes(*val, r, u)
            if (f >= 5).mean() <= 0.02 and np.percentile(f, 90) <= 2.5:
                umbral = u
                break
        res = {}
        for parte in ("validacion", "prueba"):
            f, p = porcentajes([i for _, i in sel[parte]], [c for c, _ in sel[parte]], r, umbral)
            _, p2 = porcentajes([i for _, i in sel[parte]], [c for c, _ in sel[parte]], r, UMBRAL_PODRIDA)
            res[parte] = {"frescas_mediana_pct": round(float(np.median(f)), 2),
                          "frescas_con_5pct_o_mas": round(float((f >= 5).mean()), 3),
                          "podridas_mediana_pct": round(float(np.median(p)), 2),
                          "podridas_con_5pct_o_mas": round(float((p >= 5).mean()), 3),
                          f"podridas_con_{DESCARTE[fruta]}pct_o_mas": round(float((p >= DESCARTE[fruta]).mean()), 3),
                          "podridas_mediana_pct_con_umbral_podrida": round(float(np.median(p2)), 2),
                          "n_frescas": len(f), "n_podridas": len(p)}
            print(f"{fruta:8s} umbral {umbral} [{parte}] frescas: mediana {np.median(f):.1f} %, con ≥5 %: {100 * (f >= 5).mean():.1f} %"
                  f" | podridas: mediana {np.median(p):.1f} %, con ≥{DESCARTE[fruta]} %: {100 * (p >= DESCARTE[fruta]).mean():.0f} %")
        salida["frutas"][fruta] = {"umbral_fresca": umbral, "umbral_podrida": UMBRAL_PODRIDA,
                                   "ln_razon_x10": np.clip(np.round(r * 10), -99, 99).astype(int).tolist(),
                                   "resultados": res}
    with open(os.path.join(RAIZ, "colores_dano.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False)
    print("Guardado: colores_dano.json")


if __name__ == "__main__":
    main()
