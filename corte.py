"""
FRUTA PARTIDA: ¿QUÉ FRUTA ES? ¿ESTÁ SANA O MALA POR DENTRO?

Cuando la fruta se parte a la mitad, la cámara ya no ve la piel sino la CARA DEL CORTE: la carne, el
corazón o las semillas y un borde delgado de piel. El producto sigue siendo el mismo de productos.py
(Naranja, Limón, Manzana roja, Manzana verde, Mango, Banano o Pera; cualquier otra fruta, Genérico), con
los mismos estados BUENO / REGULAR / DESCARTE y la misma forma de decidir que la fruta entera
(frescura.decidir): una red neuronal junto con el daño medido. Solo cambia lo que se mira:

1) Una RED NEURONAL (MobileNetV2, ver entrenar_corte.py) entrenada con fotos reales de frutas partidas
   (Wikimedia Commons y Openverse, licencias libres; ver datos_corte.py). Sus 9 clases:
       no_partida · manzana · pera · naranja · limon · mango · banano · otra · mala
   P(partida) = 1 − P(no_partida). Si es ≥ P_PARTIDA, la fruta se analiza como partida.
   P(mala) = P(mala) / P(partida): qué tan mala se ve por dentro (cualquier fruta).
   La fruta es la más probable entre las 7 clases de fruta.

2) La FORMA DEL CORTE, con cálculo integral, para la pareja más difícil: manzana o pera. El CENTROIDE de la
   sección (primer momento del área entre curvas dividido por el área)
       x̄ = ∫ₐᵇ x·[f(x) − g(x)] dx  /  ∫ₐᵇ [f(x) − g(x)] dx
   medido desde el extremo más angosto, como fracción del largo L:
     - manzana partida a lo largo: casi simétrica, x̄/L ≈ 0.50
     - pera partida a lo largo: tiene CUELLO; la carne se concentra en la base ancha, x̄/L ≈ 0.55-0.62
   Partidas por el ecuador, las dos son redondas: ahí decide la red (el corazón, la carne, la piel del borde).
   Manzana roja o verde: el color de la piel del borde del corte.

POR DENTRO, el DAÑO es la carne café u oscura (podredumbre, golpes, gusano, moho del corazón). Su área es
una suma doble de Riemann sobre los píxeles dañados, A_daño ≈ Σ ΔA con ΔA = (1/k)² cm², como porcentaje del
área del corte (REGULAR desde 8 %, DESCARTE desde 20 %). Las semillas y las líneas finas del corazón no
cuentan. Solo decide en manzana y pera (carne crema y pareja); en las demás frutas decide la red.

El estado, como en frescura.decidir:
    P(mala) ≥ MALA            -> DESCARTE (la red la ve mala por dentro)
    DUDA ≤ P(mala) < MALA     -> REGULAR, o DESCARTE si el daño medido ya lo exige
    P(mala) < DUDA            -> manzana y pera: decide el daño medido por dentro (BUENO, REGULAR o DESCARTE);
                                 las demás frutas: BUENO
"""
import json
import os
import threading

import cv2
import numpy as np

RAIZ = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(RAIZ, "modelo_corte.onnx")
RUTA_INFO = os.path.join(RAIZ, "modelo_corte.json")

# Umbrales: los mismos de la red fresco/podrido (frescura.RED_PODRIDO y frescura.RED_DUDA)
P_PARTIDA = 0.5
MALA = 0.5
DUDA = 0.4

FRUTAS = ["manzana", "pera", "naranja", "limon", "mango", "banano", "otra"]
# El daño medido por dentro solo es confiable donde la carne es crema y pareja (manzana y pera). En cítricos,
# mango, banano y otras, la carne tiene color, gajos, fibras o semillas que el daño medido confundiría
# (con las fotos de prueba, un tercio de las sanas pasaba de 15 %): ahí decide solo la red.
CARNE_CLARA = ("manzana", "pera")
DANO_REGULAR, DANO_DESCARTE = 8.0, 20.0        # % del corte con carne café u oscura (manzana y pera)
# fruta de la red -> producto de productos.py (la manzana se decide roja o verde por la piel del borde)
PRODUCTO = {"pera": "Pera", "naranja": "Naranja", "limon": "Limón", "mango": "Mango", "banano": "Banano",
            "otra": "Genérico"}
NOMBRE = {"manzana": "manzana", "pera": "pera", "naranja": "naranja", "limon": "limón", "mango": "mango",
          "banano": "banano", "otra": "otra fruta"}

_red = None          # None = sin cargar; False = no hay modelo
_info = {}
_candado = threading.Lock()


def disponible():
    global _red, _info
    if _red is None:
        try:
            with open(RUTA_INFO, encoding="utf-8") as f:
                _info = json.load(f)
            _red = cv2.dnn.readNetFromONNX(RUTA_MODELO)
        except (OSError, ValueError, cv2.error) as e:
            print("Red de la fruta partida no disponible:", e)
            _red = False
    return _red is not False


def fruta_de_producto(nombre):
    """Producto de productos.py -> fruta de la red (para cuando el producto se elige a mano)."""
    if nombre.startswith("Manzana"):
        return "manzana"
    return next((k for k, v in PRODUCTO.items() if v == nombre), "otra")


def recorte(imagen, contorno, margen=0.08):
    """Cuadrado alrededor del producto (lo que quede fuera de la imagen, blanco), como al entrenar."""
    H, W = imagen.shape[:2]
    x, y, w, h = cv2.boundingRect(contorno)
    lado = max(int(round(max(w, h) * (1 + 2 * margen))), 8)
    x0, y0 = int(round(x + w / 2 - lado / 2)), int(round(y + h / 2 - lado / 2))
    cuadro = np.full((lado, lado, 3), 255, np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + lado, W), min(y0 + lado, H)
    cuadro[ya - y0:yb - y0, xa - x0:xb - x0] = imagen[ya:yb, xa:xb]
    return cuadro


def probabilidades(cuadro_bgr):
    """Las probabilidades de la red (softmax) para una imagen ya recortada."""
    if not disponible():
        raise RuntimeError("No está el modelo (modelo_corte.onnx): corra entrenar_corte.py")
    n = _info["entrada"]
    x = cv2.resize(cuadro_bgr, (n, n), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - np.float32(_info["media"])) / np.float32(_info["desv"])
    blob = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    with _candado:
        _red.setInput(blob)
        z = _red.forward().reshape(-1).astype(np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def evaluar(imagen, contorno):
    """Lo que ve la red: P(partida), qué fruta partida es y P(mala por dentro). None si no hay modelo."""
    if not disponible():
        return None
    p = dict(zip(_info["clases"], probabilidades(recorte(imagen, contorno)).tolist()))
    partida = max(1.0 - p["no_partida"], 1e-9)
    total = max(sum(p[k] for k in FRUTAS), 1e-9)
    return {
        "partida": round(partida, 4),
        "frutas": {k: round(p[k] / total, 4) for k in FRUTAS},         # entre las frutas partidas
        "mala": round(min(p["mala"] / partida, 1.0), 4),                 # qué tan mala se ve por dentro
        "umbrales": [DUDA, MALA],
        "probabilidades": {k: round(v, 4) for k, v in p.items()},
    }


# ---------------------------------------------------------------- forma del corte: el centroide
def centroide(med):
    """
    Centroide de la sección: x̄ = ∫ x (f − g) dx / ∫ (f − g) dx (sumas de Riemann con Δx = 1 px),
    como fracción del largo, medido desde el extremo MÁS ANGOSTO (el cuello de la pera).
    0.50 = simétrica (manzana); 0.55-0.62 = carne corrida hacia la base ancha (pera).
    """
    x, h = med["x_cm"], med["f_cm"] - med["g_cm"]
    L = med["largo_cm"]
    if L <= 0 or h.sum() <= 0:
        return 0.5
    t = float((x * h).sum() / h.sum() / L)
    return max(t, 1 - t)                  # desde el extremo angosto: la base ancha queda después de la mitad


def cuello(med):
    """Ancho cerca del extremo angosto (a 20 % del largo) / ancho máximo: pera ~0.45-0.65; manzana ~0.75-0.9."""
    h = med["f_cm"] - med["g_cm"]
    n = len(h)
    if n < 10:
        return 1.0
    a, b = float(h[int(0.2 * n)]), float(h[int(0.8 * n)])
    return min(a, b) / max(float(h.max()), 1e-9)


def manzana_roja(color_bgr, mascara):
    """¿Manzana roja o verde/amarilla? El color de la piel en el borde del corte (un anillo delgado, del 4 % del
    diámetro, y solo los píxeles de color vivo: la carne crema casi no tiene saturación)."""
    area = cv2.countNonZero(mascara)
    k = max(3, int(0.04 * np.sqrt(4 * area / np.pi))) | 1
    borde = (mascara > 0) & (cv2.erode(mascara, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) == 0)
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)[borde]
    con_color = hsv[(hsv[:, 1] > 90) & (hsv[:, 2] > 50)]
    if len(con_color) < 20:
        return False
    h = con_color[:, 0]
    rojo = ((h <= 10) | (h >= 160)).mean()
    verde = ((h >= 25) & (h <= 60)).mean()
    return bool(rojo > 0.6 * verde)


def decidir_fruta(red, med, color_bgr=None, mascara=None):
    """
    ¿Qué fruta partida es? Lo que ve la red y, para manzana o pera, la forma del corte: el centroide y el cuello
    suman evidencia a favor de la pera en escala logarítmica (log-momios).
    Devuelve (producto, {fruta: probabilidad}, rasgos de forma).
    """
    t, c = centroide(med), cuello(med)
    fr = dict(red["frutas"])
    pm, pp = max(fr["manzana"], 1e-4), max(fr["pera"], 1e-4)
    z = np.log(pp / pm)
    # (una forma redonda apenas sugiere manzana: una pera partida por el ecuador también es redonda)
    z += 2.0 * float(np.clip((t - 0.535) / 0.03, -0.5, 2.0)) + 1.5 * float(np.clip((0.72 - c) / 0.1, -0.5, 2.0))
    p_pera = float(1 / (1 + np.exp(-z)))
    pareja = fr["manzana"] + fr["pera"]
    fr["manzana"], fr["pera"] = pareja * (1 - p_pera), pareja * p_pera
    fruta = max(fr, key=fr.get)
    if fruta == "manzana":
        roja = manzana_roja(color_bgr, mascara) if color_bgr is not None else True
        producto = "Manzana roja" if roja else "Manzana verde"
    else:
        producto = PRODUCTO[fruta]
    return producto, {k: round(v, 4) for k, v in fr.items()}, {"centroide": round(t, 3), "cuello": round(c, 3)}


# ---------------------------------------------------------------- daño por dentro
def _cie_lab(lab_cv):
    """Lab de OpenCV (8 bits) -> CIE L* (0-100), a*, b*."""
    L, a, b = (np.asarray(lab_cv, np.float64)[..., i] for i in range(3))
    return L * 100 / 255, a - 128, b - 128


def indice_pardeamiento(lab_cv):
    """Índice de pardeamiento (browning index) de la ciencia de alimentos:
       x = (a* + 1.75 L*) / (5.645 L* + a* − 3.012 b*),  BI = 100 (x − 0.31) / 0.17.
    Carne de manzana recién cortada: BI ≈ 20-35; oxidada al aire: 45 o más (depende también de la luz)."""
    L, a, b = _cie_lab(lab_cv)
    x = (a + 1.75 * L) / np.maximum(5.645 * L + a - 3.012 * b, 1e-6)
    return 100 * (x - 0.31) / 0.17


def dano_interior(color_bgr, mascara, borde=0.06):
    """
    Carne dañada en la cara del corte. Se compara cada píxel de la carne con la carne SANA de esa misma
    fruta (su color típico) y con la luz que le llega (superficie ajustada, como en vision.iluminacion):
      - más oscuro que la luz que le llega (L < 72 % de lo esperado), o
      - más café: algo más oscuro (L < 88 %) y bastante más rojizo o amarillo que la carne sana.
    No cuentan el borde de piel (6 % del diámetro), el corazón (manchas pequeñas cerca del centro: las
    semillas) ni las estructuras delgadas (la estrella del corazón, el canal del tallo, los gajos).
    Devuelve (daño, carne, info): máscaras 0/255 y {pardeamiento BI de la carne sana, color de referencia}.
    """
    import vision
    area = cv2.countNonZero(mascara)
    diam = np.sqrt(4 * area / np.pi)
    k = max(3, int(borde * diam)) | 1
    carne = cv2.erode(mascara, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    vacio = np.zeros_like(mascara)
    if cv2.countNonZero(carne) < 50:
        return vacio, carne, {"pardeamiento": None, "referencia": None}
    lab = cv2.cvtColor(cv2.GaussianBlur(color_bgr, (3, 3), 0), cv2.COLOR_BGR2Lab)
    L = lab[..., 0].astype(np.float32)
    en = carne > 0
    Lc = L[en]
    # carne sana de referencia: los píxeles más claros (la mitad superior en luminosidad)
    claros = en & (L >= np.percentile(Lc, 50))
    ref = np.median(lab[claros].astype(np.float32), axis=0)
    esperado = vision.iluminacion(L, en)
    a, b = lab[..., 1].astype(np.float32), lab[..., 2].astype(np.float32)
    oscuro = L < 0.72 * esperado
    cafe = (L < 0.88 * esperado) & (((a - ref[1]) > 7) | ((b - ref[2]) > 14))
    dano = ((oscuro | cafe) & en).astype(np.uint8) * 255
    # se quitan líneas finas (los haces del corazón, el canal del tallo) y puntitos (textura, reflejos)
    lado = max(3, int(round(0.02 * diam)) | 1)
    dano = cv2.morphologyEx(dano, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lado, lado)))
    # el CORAZÓN (semillas y su cavidad) no es daño: manchas pequeñas (< 4 % del corte cada una) cerca
    # del centro de la cara. Tampoco las estructuras DELGADAS (la estrella del corazón, el canal del tallo,
    # el cáliz; menos de 10 % del diámetro de ancho): una mancha de podredumbre es un parche grueso.
    # Una podredumbre del corazón es más grande y sí cuenta.
    m = cv2.moments(mascara, binaryImage=True)
    cx, cy = m["m10"] / max(m["m00"], 1), m["m01"] / max(m["m00"], 1)
    grosor = cv2.distanceTransform(dano, cv2.DIST_L2, 3)       # radio del mayor círculo que cabe en cada mancha
    n, etiq, stats, centros = cv2.connectedComponentsWithStats(dano, connectivity=8)
    for i in range(1, n):
        a_i = stats[i, cv2.CC_STAT_AREA]
        comp = etiq == i
        cerca = np.hypot(centros[i][0] - cx, centros[i][1] - cy) < 0.3 * diam
        delgada = grosor[comp].max() < 0.05 * diam and a_i < 0.05 * area
        if a_i < 0.003 * area or (cerca and a_i < 0.04 * area) or delgada:
            dano[comp] = 0
    return dano, carne, {"pardeamiento": round(float(indice_pardeamiento(ref)), 1),
                         "referencia": [round(float(v), 1) for v in ref]}


def estado_por_dano(fruta, dano_pct):
    """El estado que daría solo el daño medido por dentro (manzana y pera; en las demás no decide)."""
    if fruta not in CARNE_CLARA:
        return "BUENO"
    return "DESCARTE" if dano_pct >= DANO_DESCARTE else "REGULAR" if dano_pct >= DANO_REGULAR else "BUENO"


def decidir(estado_calculo, red, dano_pct, fruta="manzana"):
    """Estado final con la red y el daño medido por dentro (como frescura.decidir). Devuelve (estado, motivo)."""
    mide = fruta in CARNE_CLARA
    if red is None:
        if mide:
            return estado_calculo, f"Decide el daño medido por dentro ({dano_pct:.1f} % del corte)."
        return estado_calculo, "Sin la red de la fruta partida no se puede saber si está mala por dentro."
    P = red["mala"]
    if P >= MALA:
        return "DESCARTE", f"La red la ve mala por dentro ({100 * P:.0f} %)."
    if P >= DUDA:
        if estado_calculo == "DESCARTE":
            return "DESCARTE", f"Daño por dentro de {dano_pct:.1f} % y la red duda ({100 * P:.0f} % mala)."
        return "REGULAR", f"La red duda ({100 * P:.0f} % mala por dentro): conviene revisarla."
    if not mide:
        return "BUENO", (f"La red la ve sana por dentro ({100 * (1 - P):.0f} %). En {NOMBRE[fruta]} la carne tiene "
                         f"color, gajos o semillas: el daño medido ({dano_pct:.1f} %) no decide.")
    return estado_calculo, (f"La red la ve sana por dentro ({100 * (1 - P):.0f} %): decide el daño medido "
                            f"({dano_pct:.1f} % del corte).")


def texto(r):
    """Resumen corto para la lámina, la ventana de escritorio y el CSV: 'Por dentro: sana 96 %' o 'mala 88 %'."""
    red = (r.get("corte") or {}).get("red")
    if not red:
        return f"Por dentro: daño {r['dano_pct']:.1f} %"
    P = red["mala"]
    if P >= MALA:
        return f"Por dentro: mala {100 * P:.0f} %"
    if P >= DUDA:
        return f"Por dentro: dudosa ({100 * P:.0f} % mala)"
    return f"Por dentro: sana {100 * (1 - P):.0f} %"
