"""
07_metricas_completas.py
=========================
Una sola pasada sobre los 24 cubos que calcula, para los 8 indices a la vez:

  - Estadistica descriptiva completa por toma (media, varianza, min, max,
    percentiles, outliers por criterio de Tukey, asimetria, curtosis, CV).
    `indices_maestro.csv` solo trae mediana + IQR; esto lo completa.
  - Correlacion cruzada entre indices, a nivel de PIXEL y a nivel de TOMA,
    con R^2 -- para saber cuales de los 8 aportan informacion independiente
    y cuales son redundantes entre si.
  - Incidencia y severidad (metricas de fitopatologia adaptadas a pixeles):
    "que fraccion del dosel esta afectada" y "que tan afectada esta",
    que son dos cosas distintas que la mediana confunde en un solo numero.
  - Autocorrelacion espacial (I de Moran) sobre el mapa del indice: distingue
    un patron AGRUPADO (estres real, que afecta hojas enteras) de uno
    DISPERSO (ruido de pixel).

Por que una sola pasada: cada cubo son 161 MB y hay 24. Cargarlos una vez y
calcular todo de golpe evita releerlos por cada metrica.

Salidas (en salidas/):
    metricas_completas.csv        24 tomas x 8 indices, ~25 estadisticos
    correlacion_pixel.csv         matriz R^2 entre indices, nivel pixel
    correlacion_toma.csv          matriz R^2 entre indices, nivel toma
    incidencia_severidad.csv      incidencia/severidad por toma
    _muestra_pixeles.npz          submuestra pareada para las figuras

Requisitos: numpy, pandas, scipy, opencv, scikit-image
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas

DATOS = rutas.DATOS


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


seg = _importar(BASE / "02_mascara_e_indices.py", "seg")
lote = _importar(BASE / "05_lote_indices.py", "lote")
mr = _importar(BASE / "11_mascara_rgb.py", "mr")

PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]
ORDEN_IND = ["GNDVI", "NDVI", "NDRE", "CI_RE", "CI_green", "CVI", "RE_R", "MSR_RE"]
CONTROLES = ["planta_01", "planta_06"]

DOSIS = {"planta_01": 0.0, "planta_02": 0.5, "planta_03": 1.0, "planta_04": 1.5,
         "planta_05": 3.0, "planta_06": 0.0, "planta_07": 1.5, "planta_08": 3.0}
VARIEDAD = {"planta_01": "Nacional", "planta_02": "Nacional", "planta_03": "Nacional",
            "planta_04": "Nacional", "planta_05": "Nacional",
            "planta_06": "CCN51", "planta_07": "CCN51", "planta_08": "CCN51"}

N_MUESTRA = 40000   # pixeles por toma que se guardan para correlacion/figuras
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------
# PASO 7.1 - ESTADISTICA DESCRIPTIVA COMPLETA
# --------------------------------------------------------------------------

def describir(a):
    """
    ~25 estadisticos de una distribucion de pixeles.

    Sobre min/max: en una distribucion de ~500 mil pixeles el minimo y el
    maximo son casi siempre pixeles de borde o de ruido, no valores
    representativos. Se reportan porque se pidieron, pero al lado van p01 y
    p99, que son los extremos ROBUSTOS -- esos si se pueden interpretar.

    Sobre outliers: se usa el criterio de Tukey (fuera de Q1-1.5*IQR o
    Q3+1.5*IQR). Con cientos de miles de pixeles siempre habra muchos; el
    numero NO significa "errores", significa cuanta masa vive en las colas.
    """
    q = np.percentile(a, [1, 5, 25, 50, 75, 95, 99])
    iqr = q[4] - q[2]
    val_bajo, val_alto = q[2] - 1.5 * iqr, q[4] + 1.5 * iqr
    n_out_bajo = int((a < val_bajo).sum())
    n_out_alto = int((a > val_alto).sum())
    return {
        "n_pixeles": a.size,
        "media": a.mean(), "mediana": q[3],
        "varianza": a.var(ddof=1), "sd": a.std(ddof=1),
        "min": a.min(), "max": a.max(),
        "p01": q[0], "p05": q[1], "p25": q[2], "p75": q[4], "p95": q[5], "p99": q[6],
        "iqr": iqr, "rango": a.max() - a.min(), "rango_p01_p99": q[6] - q[0],
        "cerca_out_bajo": val_bajo, "cerca_out_alto": val_alto,
        "n_outliers_bajos": n_out_bajo, "n_outliers_altos": n_out_alto,
        "pct_outliers": 100 * (n_out_bajo + n_out_alto) / a.size,
        "asimetria": stats.skew(a), "curtosis": stats.kurtosis(a),
        "mad": np.median(np.abs(a - q[3])),
        "cv": a.std(ddof=1) / a.mean() if a.mean() != 0 else np.nan,
        "error_estandar_media": a.std(ddof=1) / np.sqrt(a.size),
    }


# --------------------------------------------------------------------------
# PASO 7.2 - AUTOCORRELACION ESPACIAL (I de Moran)
# --------------------------------------------------------------------------

def moran_i(mapa, mascara, bloque=16, min_cobertura=0.5):
    """
    I de Moran sobre una version engrosada del mapa del indice.

    Para que sirve aqui: separa dos escenarios que la desviacion estandar
    NO distingue.
      - Estres fisiologico real: afecta hojas u hojas enteras -> los valores
        bajos quedan AGRUPADOS espacialmente -> I alto (cerca de 1).
      - Ruido de sensor o de mascara: valores bajos DISPERSOS al azar por
        todo el dosel -> I cerca de 0.

    Se calcula sobre bloques de `bloque` px (promedio dentro del bloque, solo
    bloques con al menos `min_cobertura` de mascara) por dos razones: es mucho
    mas barato que pixel a pixel, y a escala de pixel la autocorrelacion mide
    sobre todo el desenfoque optico, no la biologia.

    Vecindad tipo torre (4 vecinos). Devuelve NaN si quedan < 30 bloques.
    """
    h, w = mapa.shape
    hb, wb = h // bloque, w // bloque
    m = np.where(mascara, mapa, np.nan)[:hb * bloque, :wb * bloque]
    m = m.reshape(hb, bloque, wb, bloque)
    cob = mascara[:hb * bloque, :wb * bloque].reshape(hb, bloque, wb, bloque)
    cob = cob.mean(axis=(1, 3))
    with np.errstate(invalid="ignore"):
        grid = np.nanmean(m, axis=(1, 3))
    grid[cob < min_cobertura] = np.nan

    val = grid[np.isfinite(grid)]
    if val.size < 30:
        return np.nan
    z = grid - val.mean()
    z_fin = np.nan_to_num(z, nan=0.0)
    ok = np.isfinite(grid).astype(float)

    num = w_sum = 0.0
    for dy, dx in [(0, 1), (1, 0)]:                       # pares no repetidos
        a = z_fin[:hb - dy, :wb - dx] * ok[:hb - dy, :wb - dx]
        b = z_fin[dy:, dx:] * ok[dy:, dx:]
        pares = ok[:hb - dy, :wb - dx] * ok[dy:, dx:]
        num += 2 * (a * b).sum()                          # x2: la vecindad es simetrica
        w_sum += 2 * pares.sum()
    den = (z_fin[np.isfinite(grid)] ** 2).sum()
    if den == 0 or w_sum == 0:
        return np.nan
    return (val.size / w_sum) * (num / den)


# --------------------------------------------------------------------------
# PASO 7.3 - PASADA PRINCIPAL
# --------------------------------------------------------------------------

def pasada_completa(metodo_mascara="espectral"):
    """
    metodo_mascara : "espectral" (default, como antes) / "exg" / "sam2".
    Con "exg" o "sam2" la mascara sale de mr.mascara_desde_rgb() (script 11)
    en vez de seg.mascara_hoja() -- ver la comparativa del script 12 antes
    de tratar los numeros de "sam2" como definitivos (rellena huecos entre
    hojas con maceta/tierra/sombra).
    """
    tomas_info = None
    if metodo_mascara != "espectral":
        tomas_info = {(t["planta"], t["visita"]): t for t in lote.listar_tomas(DATOS)}

    filas, muestras = [], {}
    for planta in PLANTAS:
        for visita in VISITAS:
            cubo = np.load(rutas.cubo(planta, visita))
            indices = seg.calcular_indices(cubo)
            if metodo_mascara == "espectral":
                mascara = seg.mascara_hoja(cubo)
            else:
                t = tomas_info[(planta, visita)]
                mascara, _ = mr.mascara_desde_rgb(t["carpeta"], t["prefijo"], cubo,
                                                   metodo=metodo_mascara)

            # submuestra PAREADA: los mismos pixeles para los 8 indices, que es
            # lo que hace valida la correlacion cruzada entre ellos
            ys, xs = np.where(mascara)
            fin = np.ones(ys.size, dtype=bool)
            for ind in ORDEN_IND:
                fin &= np.isfinite(indices[ind][ys, xs])
            ys, xs = ys[fin], xs[fin]
            sel = RNG.choice(ys.size, min(N_MUESTRA, ys.size), replace=False)
            muestras[f"{planta}_{visita}"] = np.column_stack(
                [indices[ind][ys[sel], xs[sel]] for ind in ORDEN_IND]).astype(np.float32)

            for ind in ORDEN_IND:
                a = indices[ind][mascara]
                a = a[np.isfinite(a)]
                fila = {"planta": planta, "visita": visita, "indice": ind,
                        "variedad": VARIEDAD[planta], "dosis_ug_L": DOSIS[planta]}
                fila.update(describir(a))
                if ind in ("GNDVI", "NDVI", "CI_RE"):
                    fila["moran_i"] = moran_i(indices[ind], mascara)
                filas.append(fila)
            print(f"  {planta} {visita}: {int(mascara.sum()):,} px de mascara")
    return pd.DataFrame(filas), muestras


# --------------------------------------------------------------------------
# PASO 7.4 - CORRELACION CRUZADA ENTRE INDICES
# --------------------------------------------------------------------------

def matriz_r2(M, etiquetas):
    """R^2 (Pearson al cuadrado) entre cada par de columnas."""
    R = np.corrcoef(M, rowvar=False)
    return pd.DataFrame(R ** 2, index=etiquetas, columns=etiquetas), pd.DataFrame(
        R, index=etiquetas, columns=etiquetas)


# --------------------------------------------------------------------------
# PASO 7.5 - INCIDENCIA Y SEVERIDAD
# --------------------------------------------------------------------------

def incidencia_severidad(muestras, indice="GNDVI"):
    """
    Adaptacion de las metricas clasicas de fitopatologia a datos de pixel.

    En un estudio de enfermedad se cuentan dos cosas distintas:
        incidencia = que PROPORCION de las unidades esta afectada
        severidad  = que tan afectada esta cada una de las afectadas
    Un indice de enfermedad las combina (incidencia x severidad).

    Aqui la "unidad" es el pixel de hoja:
        umbral     = percentil 25 de los pixeles de las 2 plantas CONTROL
                     de ESA MISMA mision
        incidencia = % de pixeles de la planta por debajo del umbral
        severidad  = cuanto por debajo estan, en %, los que si estan debajo
        indice     = incidencia x severidad / 100

    Dos decisiones importantes:
      - El umbral se recalcula POR MISION. Eso descuenta el efecto de
        iluminacion (que ya se documento como comun a las 8 plantas) igual
        que hace el centrado por mision, y hace comparables las 3 visitas.
      - Es una escala RELATIVA a los controles de este experimento, no un
        umbral fisiologico absoluto. Sin panel de calibracion no existe tal
        umbral absoluto. Sirve para ordenar plantas entre si, no para decir
        "esta planta esta enferma".
    """
    col = ORDEN_IND.index(indice)
    filas = []
    for visita in VISITAS:
        ref = np.concatenate([muestras[f"{c}_{visita}"][:, col] for c in CONTROLES])
        umbral = np.percentile(ref, 25)
        for planta in PLANTAS:
            a = muestras[f"{planta}_{visita}"][:, col]
            bajo = a[a < umbral]
            inc = 100 * bajo.size / a.size
            sev = 100 * np.mean((umbral - bajo) / umbral) if bajo.size else 0.0
            filas.append({"planta": planta, "visita": visita, "indice": indice,
                          "variedad": VARIEDAD[planta], "dosis_ug_L": DOSIS[planta],
                          "umbral_control_p25": umbral,
                          "incidencia_pct": inc, "severidad_pct": sev,
                          "indice_afectacion": inc * sev / 100})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    metodo_mascara = sys.argv[1] if len(sys.argv) > 1 else rutas.METODO_POR_DEFECTO

    print("=" * 66)
    print(f"Metricas completas: 24 tomas x 8 indices, una sola pasada "
          f"(mascara: {metodo_mascara})")
    print("=" * 66)

    df, muestras = pasada_completa(metodo_mascara)
    df.to_csv(rutas.tabla("metricas_completas", metodo_mascara), index=False)
    print(f"\nmetricas_completas.csv [{metodo_mascara}]: {len(df)} filas "
          f"({df.n_pixeles.sum():,} pixeles resumidos)")

    np.savez_compressed(rutas.tablas(metodo_mascara) / "_muestra_pixeles.npz",
                        orden=np.array(ORDEN_IND), **muestras)

    M = np.vstack([muestras[k] for k in muestras])
    r2_px, r_px = matriz_r2(M, ORDEN_IND)
    r2_px.to_csv(rutas.tabla("correlacion_pixel", metodo_mascara))
    print(f"\ncorrelacion_pixel.csv [{metodo_mascara}]: R^2 sobre {M.shape[0]:,} pixeles")

    piv = df.pivot_table(index=["planta", "visita"], columns="indice", values="media")[ORDEN_IND]
    r2_tm, r_tm = matriz_r2(piv.values, ORDEN_IND)
    r2_tm.to_csv(rutas.tabla("correlacion_toma", metodo_mascara))
    print(f"correlacion_toma.csv [{metodo_mascara}]: R^2 sobre las 24 medias por toma")

    ins = pd.concat([incidencia_severidad(muestras, i) for i in ("GNDVI", "NDVI", "CI_RE")])
    ins.to_csv(rutas.tabla("incidencia_severidad", metodo_mascara), index=False)
    print(f"incidencia_severidad.csv [{metodo_mascara}]: incidencia / severidad / afectacion")

    print("\n--- R^2 con GNDVI (nivel pixel) ---")
    for ind in ORDEN_IND:
        if ind != "GNDVI":
            print(f"  GNDVI vs {ind:9s}: R^2 = {r2_px.loc['GNDVI', ind]:.3f}")

    print("\n--- I de Moran (agrupamiento espacial), promedio por indice ---")
    for ind in ("GNDVI", "NDVI", "CI_RE"):
        v = df[df.indice == ind].moran_i.dropna()
        print(f"  {ind:6s}: {v.mean():.3f}  (rango {v.min():.3f} a {v.max():.3f})")

    print("\nListo.")
