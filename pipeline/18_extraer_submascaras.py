"""
18_extraer_submascaras.py -- recorta subimagenes PNG de los mapas YA generados.

Solo LEE imagenes (.png/.tif) de salidas/<metodo>/mapas/ y escribe PNG en
salidas/submascaras/. No usa .npz ni toca ningun modulo del pipeline.

Flujo
  1. Agrupa los mapas por planta y mision (la fecha del nombre, YYYY-MM-DD;
     Mision 1 = fecha mas temprana). Nombre esperado:
     planta_XX_YYYY-MM-DD_INDICE.png
  2. Calibracion: abre el mapa de la Mision 1 y pide con cv2.selectROI las
     N_CAJAS cajas, una por una. Las coordenadas (x, y, w, h) se guardan en
     un JSON y no hay que volver a dibujarlas.
  3. Molde: la Caja k de la Mision 1 se aplica IGUAL en las Misiones 2 y 3.
  4. Guarda PNG reales en
     salidas/submascaras/caja_0k/<planta>_mision<n>_<indice>_caja0k.png

Uso (desde pipeline/):
    python 18_extraer_submascaras.py
    python 18_extraer_submascaras.py --recalibrar
"""
import argparse
import json
import re
import sys
from collections import defaultdict

import cv2
import numpy as np

import rutas

# --------------------------------------------------------------------------
# CONFIGURACION
# --------------------------------------------------------------------------
# Carpeta donde YA estan los mapas (imagenes).
CARPETA_MAPAS = rutas.SALIDAS / "exg" / "mapas"
# Carpeta de salida (se crea sola).
CARPETA_SALIDA = rutas.SALIDAS / "submascaras"
# Indices a recortar (el sufijo del nombre). None = todos los que haya.
INDICES = ("GNDVI",)
# Numero de cajas a dibujar.
N_CAJAS = 8
# Extensiones de entrada aceptadas.
EXTENSIONES = {".png", ".tif", ".tiff"}
# "por_planta": las cajas se dibujan sobre la Mision 1 de CADA planta
#               (cada mapa es una planta distinta).
# "global":     se dibujan una vez sobre la Mision 1 de la primera planta y
#               se aplican a todas.
MODO_CALIBRACION = "por_planta"
# Lado mayor de la ventana de calibracion (solo reduce lo que se muestra).
VENTANA_MAX = 1100

RE_NOMBRE = re.compile(r"^(?P<planta>.+?)_(?P<fecha>\d{4}-\d{2}-\d{2})_(?P<indice>.+)$")


# --------------------------------------------------------------------------
# LECTURA
# --------------------------------------------------------------------------
def leer_imagen(ruta):
    img = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"No se pudo leer {ruta}")
    return img


def para_mostrar(img):
    """BGR uint8; si hay canal alfa se compone sobre gris para verlo bien."""
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        fondo = np.full_like(img[:, :, :3], 90, dtype=np.uint8)
        return (img[:, :, :3] * a + fondo * (1 - a)).astype(np.uint8)
    return img


def descubrir():
    """{(planta, indice): {fecha: Path}} con fechas ordenadas."""
    if not CARPETA_MAPAS.is_dir():
        sys.exit(f"No existe CARPETA_MAPAS: {CARPETA_MAPAS}")
    grupos = defaultdict(dict)
    for f in sorted(CARPETA_MAPAS.iterdir()):
        if f.suffix.lower() not in EXTENSIONES:
            continue
        m = RE_NOMBRE.match(f.stem)
        if not m:
            print(f"  [aviso] nombre no reconocido, se omite: {f.name}")
            continue
        if INDICES and m["indice"] not in INDICES:
            continue
        grupos[(m["planta"], m["indice"])][m["fecha"]] = f
    if not grupos:
        sys.exit(f"No hay imagenes {sorted(EXTENSIONES)} de {INDICES} en {CARPETA_MAPAS}")
    return {k: dict(sorted(d.items())) for k, d in sorted(grupos.items())}


# --------------------------------------------------------------------------
# CALIBRACION
# --------------------------------------------------------------------------
def dibujar_cajas(vis, cajas, esc):
    vis = vis.copy()
    for i, (x, y, w, h) in enumerate(cajas, 1):
        p1 = (int(x * esc), int(y * esc))
        p2 = (int((x + w) * esc), int((y + h) * esc))
        cv2.rectangle(vis, p1, p2, (0, 200, 255), 2)
        cv2.putText(vis, str(i), (p1[0] + 4, p1[1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    return vis


def calibrar(ruta, etiqueta):
    """Pide N_CAJAS con selectROI sobre el mapa de la Mision 1."""
    img = para_mostrar(leer_imagen(ruta))
    alto, ancho = img.shape[:2]
    esc = min(1.0, VENTANA_MAX / max(alto, ancho))
    base = cv2.resize(img, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
    cajas = []
    win = "Calibracion"
    while len(cajas) < N_CAJAS:
        k = len(cajas) + 1
        print(f"  [{etiqueta}] dibuja la CAJA {k}/{N_CAJAS} "
              "(ENTER/ESPACIO confirma, C cancela y repite)")
        vis = dibujar_cajas(base, cajas, esc)
        cv2.putText(vis, f"{etiqueta}  Caja {k}/{N_CAJAS}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        x, y, w, h = cv2.selectROI(win, vis, showCrosshair=False)
        if w == 0 or h == 0:
            print("    caja vacia, se repite")
            continue
        cx = max(0, int(round(x / esc)))
        cy = max(0, int(round(y / esc)))
        cw = min(int(round(w / esc)), ancho - cx)
        ch = min(int(round(h / esc)), alto - cy)
        cajas.append((cx, cy, cw, ch))
        print(f"    caja {k}: x={cx} y={cy} w={cw} h={ch}")
    cv2.destroyWindow(win)
    return cajas


def cargar_o_calibrar(clave, ruta_m1, recalibrar):
    """Cajas de una planta (o las globales), con cache en JSON.

    La cache solo vale si se calibro sobre una imagen del MISMO tamano que la
    Mision 1 actual; si no, las coordenadas no mapean a esta imagen y se
    vuelve a calibrar (evita reusar cajas de otra version del script)."""
    alto, ancho = leer_imagen(ruta_m1).shape[:2]
    json_path = CARPETA_SALIDA / f"cajas_{clave}.json"
    if json_path.exists() and not recalibrar:
        datos = json.loads(json_path.read_text())
        cajas = [tuple(c) for c in datos.get("cajas", [])]
        if len(cajas) == N_CAJAS and datos.get("tamano") == [ancho, alto]:
            print(f"  cajas de '{clave}' leidas de {json_path.name}")
            return cajas
        print(f"  [aviso] {json_path.name} es de otra imagen "
              f"({datos.get('tamano')} vs {[ancho, alto]}); se recalibra")
    cajas = calibrar(ruta_m1, clave)
    json_path.write_text(json.dumps(
        {"referencia": ruta_m1.name, "tamano": [ancho, alto],
         "formato": "x,y,w,h en pixeles de la imagen original", "cajas": cajas},
        indent=2))
    return cajas


# --------------------------------------------------------------------------
# RECORTE Y GUARDADO
# --------------------------------------------------------------------------
def recortar_y_guardar(ruta, caja, destino):
    x, y, w, h = caja
    img = leer_imagen(ruta)
    alto, ancho = img.shape[:2]
    if x + w > ancho or y + h > alto:
        print(f"    [aviso] caja fuera de {ruta.name} ({ancho}x{alto}); se recorta al borde")
    sub = img[y:y + h, x:x + w]
    if sub.size == 0:
        print("    [aviso] submascara vacia, no se guarda")
        return False
    if not cv2.imwrite(str(destino), sub):
        sys.exit(f"No se pudo escribir {destino}")
    return True


def main():
    ap = argparse.ArgumentParser(description="Recorta submascaras PNG de los mapas existentes")
    ap.add_argument("--recalibrar", action="store_true",
                    help="ignora los JSON guardados y vuelve a dibujar las cajas")
    args = ap.parse_args()

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    grupos = descubrir()
    print(f"Mapas en {CARPETA_MAPAS}: {len(grupos)} series planta/indice, "
          f"{sum(len(d) for d in grupos.values())} imagenes")

    cajas_global = None
    total = 0
    for (planta, indice), por_fecha in grupos.items():
        fechas = list(por_fecha)
        m1 = por_fecha[fechas[0]]
        print(f"\n== {planta} / {indice}: misiones {fechas} (Mision 1 = {fechas[0]}) ==")
        if MODO_CALIBRACION == "global":
            if cajas_global is None:
                cajas_global = cargar_o_calibrar("global", m1, args.recalibrar)
            cajas = cajas_global
        else:
            cajas = cargar_o_calibrar(planta, m1, args.recalibrar)

        for n_mision, (fecha, ruta) in enumerate(por_fecha.items(), 1):
            for k, caja in enumerate(cajas, 1):
                print(f"  Mision {n_mision} ({fecha}) | Caja {k}: {ruta.name} {caja}")
                carpeta = CARPETA_SALIDA / f"caja_{k:02d}"
                carpeta.mkdir(exist_ok=True)
                nombre = f"{planta}_mision{n_mision}_{indice}_caja{k:02d}.png"
                total += recortar_y_guardar(ruta, caja, carpeta / nombre)
    print(f"\nListo: {total} submascaras PNG en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
