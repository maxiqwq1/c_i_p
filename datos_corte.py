"""
FOTOS PARA ENTRENAR LA RED DE LA FRUTA PARTIDA (manzana o pera cortada a la mitad, sana o mala por dentro).

No hay un dataset listo con manzanas y peras partidas, así que se arma uno con fotos de licencia libre:
  - Wikimedia Commons: la National Fruit Collection del Reino Unido (cada foto: 4 manzanas enteras y
    2 mitades sobre fondo gris), las fotos de variedades de manzana y pera partidas de Joergens.mi,
    las categorías "Cross sections of apples/fruit", "Sliced pears", etc., y búsquedas de fruta podrida.
  - Openverse (buscador de fotos Creative Commons, sobre todo de Flickr): peras y manzanas partidas,
    y manzanas o peras podridas por dentro.
Las fotos NO se suben al repositorio: solo la lista de fuentes con su licencia y autor (corte_fuentes.json)
y las etiquetas de cada recorte (corte_etiquetas.json). Se excluyen las licencias "sin obras derivadas" (ND).

Pasos (cada uno guarda su resultado en la carpeta de datos, por defecto la de abajo):
  python datos_corte.py recolectar       lista de fotos candidatas (manifiesto.json)
  python datos_corte.py descargar        descarga las fotos (máx. 960 px de lado)
  python datos_corte.py recortar         recorta cada fruta de cada foto (una foto puede tener varias)
  python datos_corte.py detectar         más recortes: una caja por fruta con el detector OWLv2 (necesita transformers)
  python datos_corte.py pre_etiquetar    sugiere una etiqueta por recorte con CLIP (necesita open_clip_torch)
  python datos_corte.py hojas            hojas de contacto por etiqueta, para revisarlas a ojo
  python datos_corte.py etiquetas        etiquetas finales (corte_etiquetas.json) y fuentes (corte_fuentes.json)
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

RAIZ = os.path.dirname(os.path.abspath(__file__))
# carpeta de las fotos (fuera del proyecto: no se suben a GitHub); se puede cambiar con la variable DATOS_CORTE
ENTRENAMIENTO = os.environ.get("CARPETA_ENTRENAMIENTO", os.path.join(os.path.expanduser("~"), "Desktop", "Entrenamineto"))
DATOS = os.environ.get("DATOS_CORTE", os.path.join(ENTRENAMIENTO, "fruta_partida"))
UA = "fruit-cross-section-classifier/1.0 (educational project; python urllib)"
COMMONS = "https://commons.wikimedia.org/w/api.php"
OPENVERSE = "https://api.openverse.org/v1/images/"

# Clases de la red (el orden es el de la salida de la red): ¿no está partida?, ¿qué fruta partida es? (las del
# simulador; "otra" = cualquier otra fruta partida) y "mala" = cualquier fruta partida mala por dentro.
CLASES = ["no_partida", "manzana", "pera", "naranja", "limon", "mango", "banano", "otra", "mala"]
FRUTAS = ["manzana", "pera", "naranja", "limon", "mango", "banano", "otra"]
# nombres de la primera revisión (solo manzana y pera) -> clases actuales
ANTIGUAS = {"manzana_sana": "manzana", "pera_sana": "pera", "manzana_mala": "mala", "pera_mala": "mala",
            "otra_partida": "otra"}

# ---------------------------------------------------------------- fuentes
# (categoría, máximo de fotos): las categorías grandes se muestrean al azar (semilla fija)
CATEGORIAS = [
    ("Category:6 apples with 2 cross sections", 650),
    ("Category:Apples in the National Fruit Collection", 120),
    ("Category:Cross sections of apples", None),
    ("Category:Sliced apples", None),
    ("Category:JöMi Cross sections of fruits", None),
    ("Category:JöMiApfel", None),
    ("Category:JöMiBirne", None),
    ("Category:Pears on gray background", None),
    ("Category:Common pear fruit on white background", None),
    ("Category:Sliced pears", None),
    # otras frutas partidas (para que la red no llame "manzana" a cualquier fruta partida)
    ("Category:Cross sections of apricots", 40), ("Category:Cross sections of avocados", 40),
    ("Category:Cross sections of Citrus fruits", 80), ("Category:Cross sections of figs", 30),
    ("Category:Cross sections of guavas", 40), ("Category:Cross sections of kiwifruits", 40),
    ("Category:Cross sections of mangos", 40), ("Category:Cross sections of peaches and nectarines", 50),
    ("Category:Cross sections of persimmons", 30), ("Category:Cross sections of pomegranates", 30),
    ("Category:Cross sections of tomatoes", 40), ("Category:Cross sections of passion fruits", 30),
    ("Category:Cross sections of clementines", 30), ("Category:Cross sections of limes", 30),
]
# búsquedas de archivos en Commons (máximo de resultados)
BUSQUEDAS_COMMONS = [
    ('deepcat:"Pyrus communis cultivars" section', 130), ('deepcat:"Pyrus communis cultivars" sliced', 30),
    ('deepcat:"Pyrus communis cultivars" cut', 30), ('deepcat:"Pyrus communis cultivars" half', 60),
    ('Starr Pyrus communis fruit half', 60), ('Starr Pyrus fruit section', 60), ('Starr Malus fruit half', 80),
    ('Pyrus pyrifolia cross section', 30), ('pear longitudinal section fruit', 60), ('Birne halbiert', 40),
    ('Birne aufgeschnitten', 40), ('Birne Querschnitt', 40), ('pera partida', 30), ('poire coupée', 40),
    ('"Apfel Fehlstelle"', 30), ('Monilinia fructigena apple', 80), ('apple brown rot', 60), ('rotten apple', 120),
    ('apple core rot', 40), ('Kernhausfäule', 30), ('Fleischbräune', 30), ('Stippigkeit Apfel', 30),
    ('bitter pit apple', 40), ('apple internal browning', 30), ('Cydia pomonella apple', 80), ('Apfelwickler', 60),
    ('apple maggot damage', 40), ('watercore apple', 30), ('rotten pear', 60), ('pear rot fruit', 40),
    ('faule Birne', 30), ('fauler Apfel', 40), ('apple bruise', 30), ('Apfel faul aufgeschnitten', 30),
]
# búsquedas en Openverse (máximo 240 resultados por búsqueda sin cuenta)
BUSQUEDAS_OPENVERSE = [
    "halved pear", "pear half", "pear halves", "cut pear", "pear cut in half", "pear cross section",
    "sliced pear", "pear slice", "pear inside", "pear core", "bartlett pear cut", "anjou pear sliced",
    "bosc pear sliced", "asian pear cut", "nashi pear cut", "pear and apple cut", "pear seeds",
    "apple half", "halved apple", "apple cut in half", "apple cross section", "cut apple", "apple inside",
    "apple core seeds", "apple sliced in half", "green apple cut", "red apple cut",
    "rotten apple inside", "rotten apple cut", "apple rot", "brown apple inside", "bruised apple",
    "worm in apple", "apple worm", "codling moth", "rotten pear", "pear rot", "moldy apple", "moldy pear",
    "browned apple", "apple oxidation", "apple core", "spoiled apple", "rotten fruit cut",
    # las demás frutas del simulador, partidas (y podridas por dentro)
    "orange cut in half", "halved orange", "orange half", "orange cross section", "lemon cut in half",
    "halved lemon", "lemon half", "lime cut in half", "lime halves", "mango cut in half", "mango halves",
    "mango cross section", "banana cut in half", "banana split open", "banana cross section",
    "rotten orange inside", "moldy orange cut", "rotten lemon cut", "rotten mango inside", "rotten banana inside",
]

LICENCIAS_NO = re.compile(r"\bnd\b|no.?deriv", re.I)       # "sin obras derivadas": no se usan


def ruta(*partes):
    return os.path.join(DATOS, *partes)


# ---------------------------------------------------------------- red: con pausas y reintentos
_ultimo = {}
_candado = threading.Lock()


def pedir(url, intervalo=1.0, binario=False, intentos=8, datos=None):
    """GET (o POST si hay datos) con User-Agent, una pausa mínima por servidor y reintentos ante 429/503."""
    host = urllib.parse.urlparse(url).netloc
    for k in range(intentos):
        with _candado:
            espera = intervalo - (time.time() - _ultimo.get(host, 0.0))
            _ultimo[host] = time.time() + max(espera, 0.0)
        if espera > 0:
            time.sleep(espera)
        try:
            cuerpo = urllib.parse.urlencode(datos).encode() if datos else None
            req = urllib.request.Request(url, data=cuerpo, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                leido = r.read()
            return leido if binario else json.loads(leido)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After")
                time.sleep(float(ra) if ra and ra.isdigit() else 5 * (k + 1))
                continue
            if e.code in (400, 401, 403, 404, 410):
                return None
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(3 * (k + 1))
    return None


def commons(**p):
    """Consulta a la API de Commons (GET: sin cuenta, las peticiones POST tienen un límite mucho menor)."""
    p.update(format="json", maxlag="5")
    for _ in range(5):
        d = pedir(COMMONS + "?" + urllib.parse.urlencode(p))
        if d is None:
            raise RuntimeError("Commons no respondió")
        if d.get("error", {}).get("code") == "maxlag":
            time.sleep(5)
            continue
        return d
    raise RuntimeError("Commons está muy ocupado (maxlag)")


def _texto(html):
    return re.sub(r"<[^>]+>", "", html or "").strip()


def info_commons(titulos):
    """Licencia, autor, miniatura (máx. 960 px) y categorías de archivos de Commons."""
    salida = {}
    lote = 15                                       # títulos por consulta: la URL no debe pasar de ~4000 caracteres
    for i in range(0, len(titulos), lote):
        if i % 300 == 0:
            print(f"  licencias y miniaturas: {i}/{len(titulos)}", flush=True)
        d = commons(action="query", prop="imageinfo|categories", titles="|".join(titulos[i:i + lote]),
                    iiprop="url|size|extmetadata|mime", iiurlwidth=960, cllimit=500, clshow="!hidden")
        for p in d["query"]["pages"].values():
            ii = (p.get("imageinfo") or [{}])[0]
            if not ii or not ii.get("mime", "").startswith("image/") or ii.get("mime") == "image/svg+xml":
                continue
            em = ii.get("extmetadata", {})
            salida[p["title"]] = {
                "url": ii.get("thumburl") or ii.get("url"), "pagina": ii.get("descriptionurl"),
                "licencia": _texto(em.get("LicenseShortName", {}).get("value")),
                "autor": _texto(em.get("Artist", {}).get("value"))[:120],
                "categorias": [c["title"][9:] for c in p.get("categories", [])],
                "descripcion": _texto(em.get("ImageDescription", {}).get("value"))[:300],
            }
    return salida


def miembros(cat):
    titulos, cont = [], {}
    while True:
        d = commons(action="query", list="categorymembers", cmtitle=cat, cmtype="file", cmlimit=500, **cont)
        titulos += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            return titulos
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}


def recolectar():
    os.makedirs(DATOS, exist_ok=True)
    rnd = random.Random(11)
    candidatos = {}                                 # título -> de dónde salió
    if os.path.exists(ruta("candidatos.json")):     # la lista de Commons ya se armó antes
        with open(ruta("candidatos.json"), encoding="utf-8") as f:
            candidatos = json.load(f)
        print(f"Commons: {len(candidatos)} candidatos (guardados antes)", flush=True)
    subcats = {"Category:Cross sections of Citrus fruits"}
    for cat, maximo in ([] if candidatos else CATEGORIAS):
        lista = miembros(cat)
        if cat in subcats:                          # cítricos: también sus subcategorías
            d = commons(action="query", list="categorymembers", cmtitle=cat, cmtype="subcat", cmlimit=100)
            for s in d["query"]["categorymembers"]:
                lista += miembros(s["title"])
        if maximo and len(lista) > maximo:
            lista = rnd.sample(sorted(lista), maximo)
        for t in lista:
            candidatos.setdefault(t, cat)
        print(f"  {cat}: {len(lista)}", flush=True)
    for s, maximo in ([] if os.path.exists(ruta("candidatos.json")) else BUSQUEDAS_COMMONS):
        d = commons(action="query", list="search", srsearch=s, srnamespace=6, srlimit=min(maximo, 500))
        n = 0
        for x in d["query"]["search"]:
            if re.search(r"\.(jpe?g|png|webp|tiff?)$", x["title"], re.I):
                candidatos.setdefault(x["title"], "busqueda: " + s)
                n += 1
        print(f"  Commons «{s}»: {n}", flush=True)
    with open(ruta("candidatos.json"), "w", encoding="utf-8") as f:
        json.dump(candidatos, f, ensure_ascii=False, indent=0)
    # La dirección de la miniatura se calcula sin preguntarle a la API (que limita las consultas sin cuenta):
    # .../commons/thumb/a/ab/Nombre.jpg/960px-Nombre.jpg, con "ab" = primeros dígitos del MD5 del nombre.
    # Commons solo admite licencias libres (no hay NC ni ND); el autor y la licencia de las fotos que se
    # usen se consultan al final (paso "etiquetas").
    manifiesto = []
    for t in sorted(candidatos):
        if not re.search(r"\.(jpe?g|png)$", t, re.I):
            continue
        nombre = t[5:].replace(" ", "_")
        h = hashlib.md5(nombre.encode()).hexdigest()
        base = f"https://upload.wikimedia.org/wikipedia/commons/{h[0]}/{h[:2]}/{urllib.parse.quote(nombre)}"
        manifiesto.append({"id": "c" + hashlib.md5(t.encode()).hexdigest()[:12], "fuente": "commons",
                           "titulo": t[5:], "origen": candidatos[t],
                           "url": f"https://upload.wikimedia.org/wikipedia/commons/thumb/{h[0]}/{h[:2]}/"
                                  f"{urllib.parse.quote(nombre)}/960px-{urllib.parse.quote(nombre)}",
                           "url_respaldo": base,             # la original (si es más pequeña que 960 px)
                           "pagina": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_")),
                           "licencia": None, "autor": None, "categorias": [], "descripcion": ""})
    print(f"Commons: {len(manifiesto)} fotos", flush=True)

    # Openverse (se puede buscar aparte, en paralelo: python datos_corte.py openverse)
    while os.path.exists(ruta("openverse.en_curso")) and not os.path.exists(ruta("openverse.json")):
        time.sleep(5)
    vistos = {m["url"] for m in manifiesto}
    manifiesto += [m for m in openverse() if m["url"] not in vistos]
    with open(ruta("manifiesto.json"), "w", encoding="utf-8") as f:
        json.dump(manifiesto, f, ensure_ascii=False, indent=0)
    print(f"Total: {len(manifiesto)} fotos en el manifiesto")


def openverse():
    """Fotos de Openverse (Flickr y otros, Creative Commons sin ND). Se guardan en openverse.json; las
    búsquedas ya hechas no se repiten (si se agregan búsquedas nuevas, solo se hacen esas)."""
    if os.path.exists(ruta("openverse.json")) and os.path.exists(ruta("openverse_parcial.json")):
        with open(ruta("openverse_parcial.json"), encoding="utf-8") as f:
            if set(BUSQUEDAS_OPENVERSE) <= set(json.load(f)["busquedas"]):
                with open(ruta("openverse.json"), encoding="utf-8") as g:
                    return json.load(g)
    os.makedirs(DATOS, exist_ok=True)
    open(ruta("openverse.en_curso"), "w").close()
    manifiesto, hechas = [], []
    if os.path.exists(ruta("openverse_parcial.json")):        # se reanuda donde quedó
        with open(ruta("openverse_parcial.json"), encoding="utf-8") as f:
            parcial = json.load(f)
        manifiesto, hechas = parcial["fotos"], parcial["busquedas"]
    vistos = {m["url"] for m in manifiesto}
    for s in BUSQUEDAS_OPENVERSE:
        if s in hechas:
            continue
        n = 0
        for pagina in range(1, 13):
            d = pedir(OPENVERSE + "?" + urllib.parse.urlencode({"q": s, "page_size": 20, "page": pagina}), 1.2)
            if not d or not d.get("results"):
                break
            for r in d["results"]:
                lic = (r.get("license") or "").lower()
                if r.get("source") == "wikimedia" or "nd" in lic.split("-"):
                    continue
                original = r.get("url") or ""
                url = re.sub(r"_[bhk]\.jpg$", "_c.jpg", original)     # Flickr: 800 px en vez de 1024+
                if not url or url in vistos:
                    continue
                vistos.add(url)
                manifiesto.append({"id": "o" + hashlib.md5(url.encode()).hexdigest()[:12], "fuente": r.get("source"),
                                   "titulo": r.get("title") or "", "origen": "openverse: " + s, "url": url,
                                   "url_respaldo": original if original != url else None,
                                   "pagina": r.get("foreign_landing_url"),
                                   "licencia": f"CC {lic.upper()} {r.get('license_version') or ''}".strip()
                                   if lic not in ("cc0", "pdm") else lic.upper(),
                                   "autor": (r.get("creator") or "")[:120],
                                   "categorias": [t.get("name") for t in (r.get("tags") or [])][:20],
                                   "descripcion": ""})
                n += 1
            if d.get("page_count", 0) <= pagina:
                break
        print(f"  Openverse «{s}»: {n} nuevas", flush=True)
        hechas.append(s)
        with open(ruta("openverse_parcial.json"), "w", encoding="utf-8") as f:
            json.dump({"busquedas": hechas, "fotos": manifiesto}, f, ensure_ascii=False)
    with open(ruta("openverse.json"), "w", encoding="utf-8") as f:
        json.dump(manifiesto, f, ensure_ascii=False, indent=0)
    os.remove(ruta("openverse.en_curso"))
    return manifiesto


def cargar_manifiesto():
    with open(ruta("manifiesto.json"), encoding="utf-8") as f:
        return json.load(f)


def archivo_foto(m):
    return ruta("fotos", m["id"] + ".jpg")


def _bajar(m):
    destino = archivo_foto(m)
    if os.path.exists(destino):
        return "ya"
    host = urllib.parse.urlparse(m["url"]).netloc
    # Wikimedia pide ir despacio a los programas sin contacto en el User-Agent: 1 foto cada 3 s
    intervalo = 3.0 if "wikimedia" in host else 0.25
    datos = pedir(m["url"], intervalo, binario=True, intentos=5)
    if not datos and m.get("url_respaldo"):
        datos = pedir(m["url_respaldo"], intervalo, binario=True, intentos=3)
    if not datos:
        return "falla"
    im = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return "falla"
    h, w = im.shape[:2]
    s = 960 / max(h, w)
    if s < 1:
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(destino)
    return "ok"


def descargar():
    os.makedirs(ruta("fotos"), exist_ok=True)
    man = cargar_manifiesto()
    cuenta = {}
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(_bajar, man)):
            cuenta[r] = cuenta.get(r, 0) + 1
            if i % 100 == 0:
                print(f"  {i}/{len(man)} {cuenta} ({time.time() - t0:.0f} s)", flush=True)
    print("Descarga:", cuenta)


# ---------------------------------------------------------------- recortes: cada fruta de cada foto
LADO_RECORTE = 320


def objetos(img, max_objetos=8):
    """
    Todas las regiones que parecen un producto (no solo la mejor, como vision.segmentar): una foto de
    la National Fruit Collection tiene 6 manzanas (4 enteras y 2 mitades). Devuelve [(contorno, máscara)].
    """
    import vision
    H, W = img.shape[:2]
    lab = vision._lab(img)
    dist = vision._distancia_fondo(lab, vision._modelo_fondo(lab))
    d8 = np.clip(dist * 2, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mascara = (dist > float(np.clip(otsu / 2, 18, 45))).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, min(H, W) // 100) | 1,) * 2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, k, iterations=2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, k)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    salida = []
    for c in sorted(contornos, key=cv2.contourArea, reverse=True)[:max_objetos * 3]:
        area = cv2.contourArea(c)
        if not 0.004 <= area / (H * W) <= 0.7:
            continue
        casco = cv2.contourArea(cv2.convexHull(c))
        if casco <= 0 or area / casco < 0.75 or vision._grosor(c) < 0.05 * min(H, W):
            continue
        p = c.reshape(-1, 2)
        if np.mean((p[:, 0] <= 2) | (p[:, 1] <= 2) | (p[:, 0] >= W - 3) | (p[:, 1] >= H - 3)) > 0.05:
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        salida.append((c, m))
        if len(salida) >= max_objetos:
            break
    return salida


def cuadro(img, caja, margen=0.08, relleno=255):
    """Cuadrado alrededor de la caja (x, y, w, h), como frescura.recorte (lo de fuera, blanco)."""
    H, W = img.shape[:2]
    x, y, w, h = caja
    lado = max(int(round(max(w, h) * (1 + 2 * margen))), 8)
    x0, y0 = int(round(x + w / 2 - lado / 2)), int(round(y + h / 2 - lado / 2))
    out = np.full((lado, lado) + img.shape[2:], relleno, img.dtype)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + lado, W), min(y0 + lado, H)
    out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out


def _recortar_foto(m):
    img = cv2.imdecode(np.fromfile(archivo_foto(m), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return []
    H, W = img.shape[:2]
    filas = []
    for j, (c, masc) in enumerate(objetos(img)):
        caja = cv2.boundingRect(c)
        filas.append((f"{m['id']}_{j}", cuadro(img, caja), cuadro(masc, caja, relleno=0), list(caja)))
    # la foto completa (centrada) también es candidata: los acercamientos llenan la foto y tocan el borde
    lado = min(H, W)
    caja = ((W - lado) // 2, (H - lado) // 2, lado, lado)
    filas.append((f"{m['id']}_f", cuadro(img, caja, margen=0), None, list(caja)))
    salida = []
    for rid, im, mk, caja in filas:
        im = cv2.resize(im, (LADO_RECORTE, LADO_RECORTE), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(ruta("recortes", rid + ".jpg"))
        if mk is not None:
            mk = cv2.resize(mk, (LADO_RECORTE, LADO_RECORTE), interpolation=cv2.INTER_NEAREST)
            cv2.imencode(".png", mk)[1].tofile(ruta("recortes", rid + ".png"))
        salida.append({"id": rid, "foto": m["id"], "caja": caja, "mascara": mk is not None,
                       "n_objetos": len(filas) - 1})
    # con 2 o más frutas en la foto, la foto completa no es de ninguna clase (enteras y mitades juntas)
    return [r for r in salida if not (r["id"].endswith("_f") and r["n_objetos"] >= 2)]


def recortar():
    """Recorta las fotos nuevas (las ya recortadas se conservan, con sus etiquetas)."""
    from multiprocessing import Pool
    os.makedirs(ruta("recortes"), exist_ok=True)
    previos = []
    if os.path.exists(ruta("recortes.json")):
        with open(ruta("recortes.json"), encoding="utf-8") as f:
            previos = json.load(f)
    hechas = {r["foto"] for r in previos if not r.get("det")}
    man = [m for m in cargar_manifiesto() if os.path.exists(archivo_foto(m)) and m["id"] not in hechas]
    print(f"Recortando {len(man)} fotos nuevas…", flush=True)
    with Pool(min(8, os.cpu_count() or 2)) as p:
        partes = p.map(_recortar_foto, man, chunksize=8)
    nuevos = [r for parte in partes for r in parte]
    with open(ruta("recortes.json"), "w", encoding="utf-8") as f:
        json.dump(previos + nuevos, f, ensure_ascii=False, indent=0)
    print(f"{len(nuevos)} recortes nuevos ({sum(r['mascara'] for r in nuevos)} con silueta); total {len(previos) + len(nuevos)}")


# ---------------------------------------------------------------- recortes con un detector de objetos por texto
CONSULTAS = ["a pear cut in half", "half of a pear", "an apple cut in half", "half of an apple", "a whole pear",
             "a whole apple", "a rotten apple cut open", "a rotten pear cut open", "a fruit cut in half",
             "an orange cut in half", "a lemon cut in half", "a mango cut in half", "a banana cut in half"]


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def detectar(umbral=0.2, maximo=6):
    """
    Muchas fotos de internet tienen una fruta entera y una mitad juntas (o tocándose), y la detección por
    color del fondo las une en un solo recorte. OWLv2 (un detector de objetos que se guía por texto:
    "a pear cut in half", "a whole apple"...) da una caja por fruta. Cada caja se recorta como en la
    página (un cuadrado con margen) y se agrega a recortes.json (sin silueta). Necesita transformers.
    """
    import torch
    from PIL import Image
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    nombre = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(nombre)
    modelo = Owlv2ForObjectDetection.from_pretrained(nombre).to(disp).eval()
    with open(ruta("recortes.json"), encoding="utf-8") as f:
        recortes = json.load(f)
    hechas = {r["foto"] for r in recortes if r.get("det")}
    man = [m for m in cargar_manifiesto() if os.path.exists(archivo_foto(m)) and m["id"] not in hechas]
    print(f"Detectando frutas en {len(man)} fotos…", flush=True)
    nuevos = []
    for k, m in enumerate(man):
        img = cv2.imdecode(np.fromfile(archivo_foto(m), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        entrada = proc(text=[CONSULTAS], images=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
                       return_tensors="pt").to(disp)
        with torch.no_grad():
            salida = modelo(**entrada)
        lado = max(H, W)                       # OWLv2 rellena la foto hasta un cuadrado
        res = proc.post_process_grounded_object_detection(outputs=salida, threshold=umbral,
                                                 target_sizes=torch.tensor([[lado, lado]], device=disp))[0]
        cajas = sorted(zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()), reverse=True)
        elegidas = []
        for s, l, b in cajas:
            x0, y0, x1, y1 = max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)
            if (x1 - x0) * (y1 - y0) < 0.01 * H * W or min(x1 - x0, y1 - y0) < 24:
                continue
            if any(_iou((x0, y0, x1, y1), e[2]) > 0.5 for e in elegidas):
                continue
            elegidas.append((s, l, (x0, y0, x1, y1)))
            if len(elegidas) >= maximo:
                break
        for j, (s, l, (x0, y0, x1, y1)) in enumerate(elegidas):
            rid = f"{m['id']}_d{j}"
            caja = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
            im = cv2.resize(cuadro(img, caja), (LADO_RECORTE, LADO_RECORTE), interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(ruta("recortes", rid + ".jpg"))
            nuevos.append({"id": rid, "foto": m["id"], "caja": caja, "mascara": False, "n_objetos": len(elegidas),
                           "det": {"consulta": CONSULTAS[l], "puntaje": round(s, 3)}})
        if k % 200 == 0:
            print(f"  {k}/{len(man)} · {len(nuevos)} recortes", flush=True)
    with open(ruta("recortes.json"), "w", encoding="utf-8") as f:
        json.dump(recortes + nuevos, f, ensure_ascii=False, indent=0)
    print(f"{len(nuevos)} recortes nuevos con el detector")


# ---------------------------------------------------------------- pre-etiquetas con CLIP (se revisan a ojo)
PROMPTS = {
    "manzana": ["a photo of an apple cut in half, showing its white flesh and core", "a cross-section of a fresh apple",
                "half of a red apple, cut open", "half of a green apple, cut open",
                "an apple cut in half showing a star-shaped core with seeds"],
    "pera": ["a photo of a pear cut in half, showing its white flesh and core", "a longitudinal section of a pear",
             "half of a pear, cut open", "a cross-section of a fresh pear"],
    "naranja": ["an orange cut in half", "a cross-section of an orange", "a grapefruit cut in half",
                "a mandarin cut in half"],
    "limon": ["a lemon cut in half", "a lime cut in half", "a cross-section of a lemon", "a cross-section of a lime"],
    "mango": ["a mango cut in half", "a mango cut open showing the yellow flesh", "half of a mango with its seed"],
    "banano": ["a banana cut in half lengthwise", "a banana cut open showing the inside", "a cross-section of a banana"],
    "otra": ["a kiwi fruit cut in half", "a peach cut in half", "an avocado cut in half", "a tomato cut in half",
             "a guava cut in half", "a quince cut in half", "a potato cut in half", "a pomegranate cut open",
             "a fig cut in half", "an apricot cut in half", "a persimmon cut in half", "a passion fruit cut in half",
             "a melon cut open", "a papaya cut in half"],
    "mala": ["a fruit cut in half with brown rotten flesh inside", "a cut apple with rot and mold inside",
             "a cut fruit with a worm hole and brown damage inside", "a cut open fruit with a brown rotten core",
             "an orange cut in half with mold inside", "a mango cut open with black rotten flesh",
             "a rotten banana cut open, brown inside"],
    "no_partida": ["a photo of a whole apple", "a photo of a whole pear", "a photo of a whole fruit",
                   "a photo of several whole apples", "a rotten whole apple", "a rotten whole pear", "a ruler",
                   "a white label with text", "a measuring scale", "an empty plate", "a person", "a tree with leaves",
                   "a drawing or painting", "a page of a book", "a dish of food", "a pie or tart", "a leaf",
                   "a whole quince", "a whole orange", "a whole banana", "a whole lemon", "a whole mango"],
    "descartar": ["apple slices on a plate", "apple wedges", "a peeled apple", "cooked pears", "pear slices on a plate",
                  "a thin slice of fruit", "a bowl of chopped fruit", "dried apple rings", "canned pear halves",
                  "a pear cut into many pieces", "an apple cut into many pieces", "a blurry photo",
                  "orange wedges", "lemon slices in a drink", "banana slices", "mango cubes"],
}


def pre_etiquetar():
    import open_clip
    import torch
    from PIL import Image
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, _, prep = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=dispositivo)
    tok = open_clip.get_tokenizer("ViT-L-14")
    modelo.eval()
    etiquetas, textos = [], []
    for g, lista in PROMPTS.items():
        etiquetas += [g] * len(lista)
        textos += lista
    with torch.no_grad():
        t = modelo.encode_text(tok(textos).to(dispositivo))
        t = t / t.norm(dim=-1, keepdim=True)
    with open(ruta("recortes.json"), encoding="utf-8") as f:
        recortes = json.load(f)
    grupos = list(PROMPTS)
    idx = torch.tensor([grupos.index(e) for e in etiquetas], device=dispositivo)
    pendientes = [r for r in recortes if "clip" not in r]          # los ya etiquetados no se repiten
    for i in range(0, len(pendientes), 64):
        lote = pendientes[i:i + 64]
        ims = torch.stack([prep(Image.open(ruta("recortes", r["id"] + ".jpg")).convert("RGB")) for r in lote])
        with torch.no_grad():
            v = modelo.encode_image(ims.to(dispositivo))
            v = v / v.norm(dim=-1, keepdim=True)
            p = (100 * v @ t.T).softmax(dim=-1)
            pg = torch.zeros(len(lote), len(grupos), device=dispositivo).index_add_(1, idx, p)
        for r, fila in zip(lote, pg.cpu().numpy()):
            r["clip"] = {g: round(float(x), 3) for g, x in zip(grupos, fila)}
            r["sugerida"] = grupos[int(fila.argmax())]
        print(f"  {i + len(lote)}/{len(pendientes)}", flush=True)
    with open(ruta("recortes.json"), "w", encoding="utf-8") as f:
        json.dump(recortes, f, ensure_ascii=False, indent=0)
    from collections import Counter
    print(Counter(r["sugerida"] for r in recortes))


def hojas(clase=None, por_hoja=48, cols=8, lado=150, minimo=0.0):
    """Hojas de contacto de los recortes con esa etiqueta sugerida (o revisada), ordenadas por confianza."""
    with open(ruta("recortes.json"), encoding="utf-8") as f:
        recortes = json.load(f)
    os.makedirs(ruta("hojas"), exist_ok=True)
    clases = [clase] if clase else list(PROMPTS)
    for c in clases:
        sel = [r for r in recortes if r.get("etiqueta", r.get("sugerida")) == c and r["clip"][r["sugerida"]] >= minimo]
        sel.sort(key=lambda r: -r["clip"].get(c, 0))
        for h in range(0, len(sel), por_hoja):
            parte = sel[h:h + por_hoja]
            filas = (len(parte) + cols - 1) // cols
            hoja = np.full((filas * (lado + 16), cols * lado, 3), 30, np.uint8)
            for k, r in enumerate(parte):
                im = cv2.imdecode(np.fromfile(ruta("recortes", r["id"] + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
                im = cv2.resize(im, (lado, lado), interpolation=cv2.INTER_AREA)
                y0, x0 = (k // cols) * (lado + 16), (k % cols) * lado
                hoja[y0 + 16:y0 + 16 + lado, x0:x0 + lado] = im
                cv2.putText(hoja, f"{h + k} {int(100 * r['clip'].get(c, 0))}", (x0 + 2, y0 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imencode(".jpg", hoja, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(
                ruta("hojas", f"{c}_{h // por_hoja:02d}.jpg"))
        print(f"  {c}: {len(sel)} recortes, {(len(sel) + por_hoja - 1) // por_hoja} hojas")


# ---------------------------------------------------------------- etiquetas finales y fuentes
def completar_licencias(ids):
    """Autor y licencia de las fotos de Commons que se usan (se guardan en el manifiesto)."""
    lista = cargar_manifiesto()
    man = {m["id"]: m for m in lista}
    faltan = [man[i] for i in ids if i in man and man[i]["fuente"] == "commons" and not man[i].get("licencia")]
    if faltan:
        print(f"Consultando autor y licencia de {len(faltan)} fotos de Commons…", flush=True)
        try:
            info = info_commons(["File:" + m["titulo"] for m in faltan])
        except RuntimeError as e:
            print("  Commons no respondió; quedan sin autor (está en la página de cada foto):", e)
            info = {}
        for m in faltan:
            i = info.get("File:" + m["titulo"])
            if i:
                m["licencia"], m["autor"] = i["licencia"], i["autor"]
        with open(ruta("manifiesto.json"), "w", encoding="utf-8") as f:
            json.dump(lista, f, ensure_ascii=False, indent=0)
    return man


CONFIANZA = {"no_partida": 0.6}       # clase que entra sin revisar una por una (si CLIP está muy seguro)


def etiquetas():
    """
    Etiqueta final de cada recorte = la revisada a ojo (revision.json: {id: clase o "descartar"}) o, en las
    clases abundantes, la sugerida por CLIP si está muy segura. Las clases raras (peras, malas) solo entran
    revisadas. Guarda corte_etiquetas.json (en el proyecto) y corte_fuentes.json (autor y licencia de cada foto).
    """
    with open(ruta("recortes.json"), encoding="utf-8") as f:
        recortes = json.load(f)
    revision = {}
    if os.path.exists(ruta("revision.json")):
        with open(ruta("revision.json"), encoding="utf-8") as f:
            revision = json.load(f)
    finales = {}
    for r in recortes:
        if r["id"] in revision:
            c = ANTIGUAS.get(revision[r["id"]], revision[r["id"]])
        elif r.get("sugerida") in CONFIANZA and r["clip"][r["sugerida"]] >= CONFIANZA[r["sugerida"]]:
            c = r["sugerida"]
        else:
            continue
        if c in CLASES:
            finales[r["id"]] = {"clase": c, "revisada": r["id"] in revision}
    usadas = sorted({rid.rsplit("_", 1)[0] for rid in finales})
    man = completar_licencias(usadas)
    fuentes = [{k: man[i].get(k) for k in ("id", "fuente", "titulo", "autor", "licencia", "pagina")} for i in usadas]
    with open(os.path.join(RAIZ, "corte_etiquetas.json"), "w", encoding="utf-8") as f:
        json.dump({"clases": CLASES, "recortes": finales}, f, ensure_ascii=False, indent=0)
    with open(os.path.join(RAIZ, "corte_fuentes.json"), "w", encoding="utf-8") as f:
        json.dump({"nota": "Fotos de licencia libre usadas para entrenar la red de la fruta partida (no se "
                           "incluyen en el repositorio). Autor y licencia de cada una.", "fotos": fuentes},
                  f, ensure_ascii=False, indent=0)
    from collections import Counter
    print(f"{len(finales)} recortes de {len(usadas)} fotos:",
          dict(Counter(e["clase"] for e in finales.values())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paso", choices=["recolectar", "openverse", "descargar", "recortar", "detectar", "pre_etiquetar",
                                     "hojas", "etiquetas"])
    a = ap.parse_args()
    globals()[a.paso]()
