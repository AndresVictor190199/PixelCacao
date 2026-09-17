"""
17_descriptivos_mision.py
=========================
Estadistica descriptiva COMPLETA por planta y por mision, mapas de calor de
media y mediana, y variacion de los indices entre misiones.

POR QUE EXISTE
--------------
El informe tecnico reportaba la mediana de GNDVI por mision pero, para NDVI y
CI_RE, solo un promedio GLOBAL de las tres misiones -- se perdia justamente la
dimension temporal. Y ninguna tabla mostraba dispersion por toma. Victor pidio
(16a ronda), para cada planta y cada mision: media, mediana, minimo, maximo,
rango, desviacion estandar y varianza; mapas de calor tambien para la media;
y una forma de ver cuanto vario cada indice de una mision a otra.

DE DONDE SALEN LOS NUMEROS
--------------------------
Directamente de los `_px.npy` que guarda `05_lote_indices.py`: TODOS los
pixeles de hoja de la mascara de produccion de esa toma, sin submuestrear.
Es la misma poblacion que produce `indices_maestro.csv`; el script lo
verifica (la mediana calculada aqui tiene que coincidir con la del CSV) y
aborta si no coincide.

SOBRE MINIMO, MAXIMO Y RANGO -- se reportan, con advertencia
------------------------------------------------------------
Se piden y se entregan, pero en este dataset NO describen la hoja: los fijan
unos pocos pixeles de borde o de denominador casi nulo. Ejemplo medido,
planta_01/M1, GNDVI: minimo -0.19 y maximo 0.97, mientras el 98 % central
de los pixeles vive entre 0.19 (p01) y 0.77 (p99). En CI_RE el maximo llega
a 9.33 con p99 = 2.79. Por eso cada tabla lleva ademas p01 y p99, y el texto
del informe recomienda leer la amplitud con esos dos.

VARIACION ENTRE MISIONES -- dos versiones, y por que hacen falta las dos
-----------------------------------------------------------------------
    delta bruto      d(Ma->Mb) = x_Mb - x_Ma
    delta relativo   d_rel     = d(Ma->Mb) - promedio de d sobre las 8 plantas

El bruto responde literalmente "cuanto cambio". Pero el 45 % de la varianza
de GNDVI es efecto de mision (iluminacion comun a las 8 plantas, sin panel
de calibracion): entre M1 y M2 suben TODAS. Con el bruto esa subida comun
tapa las diferencias entre plantas. El relativo le resta el cambio promedio
de la sesion y deja solo lo que cada planta cambio distinto de las demas --
es el que sirve para comparar plantas entre si.

Uso:
    python 17_descriptivos_mision.py          # metodo por defecto (exg)
    python 17_descriptivos_mision.py sam2

Salidas (en salidas/<metodo>/):
    tablas/descriptivos_mision.csv          24 tomas x 3 indices, todos los estadisticos
    tablas/variacion_misiones.csv           delta bruto y relativo por planta y transicion
    tablas/latex/descriptivos_<IND>.tex     tablas listas para \\input en el informe
    figuras/heatmap_media_mediana_<IND>.png GNDVI, NDVI, CI_RE
    figuras/variacion_misiones_<IND>.png    GNDVI, NDVI (los indices elegidos)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paleta
import rutas

PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]
MISION = {v: i + 1 for i, v in enumerate(VISITAS)}
DOSIS = {"planta_01": 0.0, "planta_02": 0.5, "planta_03": 1.0, "planta_04": 1.5,
         "planta_05": 3.0, "planta_06": 0.0, "planta_07": 1.5, "planta_08": 3.0}
VARIEDAD = {p: ("Nacional" if int(p[-2:]) <= 5 else "CCN51") for p in PLANTAS}

INDICES_TABLA = ["GNDVI", "NDVI", "CI_RE"]
INDICES_ELEGIDOS = ["GNDVI", "NDVI"]      # CI_RE excluido de inferencia (saturacion RE)
TRANSICIONES = [(1, 2), (2, 3), (1, 3)]
NOMBRE_METODO = {"exg": "ExG", "sam2": "SAM2", "espectral": "espectral"}
ETIQ_MISION = {1: "M1\n07-06", 2: "M2\n07-14", 3: "M3\n07-20"}


def etiqueta_planta(p):
    abrev = "Nac" if VARIEDAD[p] == "Nacional" else "CCN51"
    dosis = "control" if DOSIS[p] == 0 else f"{DOSIS[p]:g} µg/L"
    return f"{p.replace('planta_', 'P')} · {abrev} · {dosis}"


# --------------------------------------------------------------------------
# CALCULO
# --------------------------------------------------------------------------

def descriptivos(metodo):
    filas = []
    for planta in PLANTAS:
        for visita in VISITAS:
            for ind in INDICES_TABLA:
                a = np.load(rutas.px(planta, visita, ind, metodo))
                a = a[np.isfinite(a)].astype(np.float64)
                p01, med, p99 = np.percentile(a, [1, 50, 99])
                filas.append({
                    "planta": planta, "visita": visita, "mision": MISION[visita],
                    "variedad": VARIEDAD[planta], "dosis_ug_L": DOSIS[planta],
                    "indice": ind, "n_pixeles": a.size,
                    "media": a.mean(), "mediana": med,
                    "minimo": a.min(), "maximo": a.max(), "rango": a.max() - a.min(),
                    "sd": a.std(ddof=1), "varianza": a.var(ddof=1),
                    "p01": p01, "p99": p99, "rango_p01_p99": p99 - p01,
                })
    return pd.DataFrame(filas)


def verificar_contra_maestro(df, metodo):
    """La mediana de aqui debe ser la de indices_maestro.csv. Si no, algo leyo otra poblacion."""
    im = pd.read_csv(rutas.tabla("indices_maestro", metodo))
    peor = 0.0
    for ind in INDICES_TABLA:
        a = df[df.indice == ind].set_index(["planta", "visita"]).mediana
        b = im.set_index(["planta", "visita"])[f"{ind}_mediana"]
        peor = max(peor, float((a - b.reindex(a.index)).abs().max()))
    if peor > 1e-9:
        raise RuntimeError(f"la mediana no coincide con indices_maestro.csv (dif max {peor:.2e})")
    print(f"  verificado contra indices_maestro.csv: diferencia maxima {peor:.1e}")


def variaciones(df):
    """Delta bruto y relativo (restando el delta medio de las 8 plantas)."""
    filas = []
    for ind in INDICES_ELEGIDOS:
        d = df[df.indice == ind]
        for est in ("media", "mediana"):
            t = d.pivot(index="planta", columns="mision", values=est)
            for a, b in TRANSICIONES:
                delta = t[b] - t[a]
                comun = delta.mean()
                for p in PLANTAS:
                    filas.append({
                        "indice": ind, "estadistico": est, "transicion": f"M{a}->M{b}",
                        "planta": p, "variedad": VARIEDAD[p], "dosis_ug_L": DOSIS[p],
                        "valor_inicial": t.loc[p, a], "valor_final": t.loc[p, b],
                        "delta": delta[p], "delta_pct": 100 * delta[p] / t.loc[p, a],
                        "delta_comun_8_plantas": comun, "delta_relativo": delta[p] - comun,
                    })
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# FIGURAS
# --------------------------------------------------------------------------

def _celdas(ax, M, cmap, vmin, vmax, fmt, fila_etiq, col_etiq, separar_en=None,
            signo=False, fontsize=10.5):
    """Mapa de calor anotado. Separacion de 1.5 px del color de superficie entre celdas."""
    im = ax.pcolormesh(M, cmap=cmap, vmin=vmin, vmax=vmax,
                       edgecolors=paleta.SUPERFICIE, linewidth=1.5)
    # con sharey=True el eje es COMPARTIDO: invertirlo en cada panel lo
    # invierte dos veces y la planta_01 termina abajo. Solo si no lo esta ya.
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            rgba = cmap((v - vmin) / (vmax - vmin + 1e-12))
            txt = (f"{v:+.4f}" if signo else f"{v:.4f}")
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center",
                    fontsize=fontsize, color=paleta.color_texto(rgba))
    ax.set_xticks(np.arange(M.shape[1]) + 0.5)
    ax.set_xticklabels(col_etiq, fontsize=10.5)
    ax.set_yticks(np.arange(M.shape[0]) + 0.5)
    ax.set_yticklabels(fila_etiq, fontsize=10.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if separar_en is not None:
        ax.axhline(separar_en, color=paleta.TINTA, linewidth=1.6)
    return im


def fig_heatmap_media_mediana(df, ind, metodo):
    """
    Media y mediana lado a lado con UNA escala compartida.

    La escala es comun a los dos paneles a proposito: asi se ve que la media
    queda sistematicamente por debajo de la mediana (distribucion con cola
    hacia valores bajos), cosa que dos escalas independientes esconderian.
    El rango de color va del minimo al maximo REAL de las 48 celdas, para que
    la rampa completa se gaste en las diferencias que existen.
    """
    d = df[df.indice == ind]
    tablas = {est: d.pivot(index="planta", columns="mision", values=est).loc[PLANTAS]
              for est in ("media", "mediana")}
    vmin = min(t.values.min() for t in tablas.values())
    vmax = max(t.values.max() for t in tablas.values())

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.4), sharey=True)
    for ax, est in zip(axes, ("media", "mediana")):
        im = _celdas(ax, tablas[est].values, paleta.SECUENCIAL, vmin, vmax, "%.4f",
                     [etiqueta_planta(p) for p in PLANTAS],
                     [ETIQ_MISION[m] for m in (1, 2, 3)], separar_en=5)
        ax.set_title(est.capitalize(), fontsize=12.5, loc="left", color=paleta.TINTA)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
    cb.set_label(f"{ind.replace('_RE', ' RE')}  (escala {vmin:.4f} – {vmax:.4f})", fontsize=10.5)
    cb.outline.set_visible(False)

    nota = ("  ·  no utilizable para inferencia: saturación de RE" if ind == "CI_RE" else "")
    fig.suptitle(f"{ind} — media y mediana por planta y misión (máscara {NOMBRE_METODO[metodo]})\n"
                 f"Nacional arriba · CCN51 abajo de la línea{nota}",
                 fontsize=12.5, x=0.01, ha="left", y=1.02, color=paleta.TINTA)
    salida = rutas.figura(f"heatmap_media_mediana_{ind}", metodo)
    fig.savefig(salida, dpi=150, bbox_inches="tight", facecolor=paleta.SUPERFICIE)
    plt.close(fig)
    print(f"  {salida.name}")


def fig_variacion(var, ind, metodo):
    """
    2x2: fila superior delta bruto, fila inferior delta relativo; columnas
    media y mediana. Escala divergente simetrica por fila (el bruto y el
    relativo tienen magnitudes distintas y no deben compartir escala).
    """
    v = var[var.indice == ind]
    col_etiq = ["M1→M2", "M2→M3", "M1→M3"]
    trans = ["M1->M2", "M2->M3", "M1->M3"]

    def matriz(est, campo, con_promedio):
        t = v[v.estadistico == est].pivot(index="planta", columns="transicion",
                                           values=campo).loc[PLANTAS, trans]
        M = t.values
        if con_promedio:
            comun = v[v.estadistico == est].groupby("transicion") \
                     .delta_comun_8_plantas.first().loc[trans].values
            M = np.vstack([M, comun])
        return M

    brutos = {e: matriz(e, "delta", True) for e in ("media", "mediana")}
    relativos = {e: matriz(e, "delta_relativo", False) for e in ("media", "mediana")}
    lim_b = max(np.abs(m).max() for m in brutos.values())
    lim_r = max(np.abs(m).max() for m in relativos.values())

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 10.8),
                             gridspec_kw={"height_ratios": [9, 8], "hspace": 0.32})
    etiq_b = [etiqueta_planta(p) for p in PLANTAS] + ["Promedio de las 8"]
    etiq_r = [etiqueta_planta(p) for p in PLANTAS]

    for j, est in enumerate(("media", "mediana")):
        imb = _celdas(axes[0, j], brutos[est], paleta.DIVERGENTE, -lim_b, lim_b, None,
                      etiq_b if j == 0 else [""] * len(etiq_b), col_etiq,
                      separar_en=5, signo=True)
        axes[0, j].axhline(8, color=paleta.TINTA, linewidth=1.6)
        axes[0, j].set_title(f"Δ bruto — {est}", fontsize=12.5, loc="left")

        imr = _celdas(axes[1, j], relativos[est], paleta.DIVERGENTE, -lim_r, lim_r, None,
                      etiq_r if j == 0 else [""] * len(etiq_r), col_etiq,
                      separar_en=5, signo=True)
        axes[1, j].set_title(f"Δ relativo — {est}", fontsize=12.5, loc="left")

    for im, fila, lim in ((imb, 0, lim_b), (imr, 1, lim_r)):
        cb = fig.colorbar(im, ax=axes[fila, :], shrink=0.9, pad=0.02)
        cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%+.3f"))
        cb.set_label("azul = aumenta · rojo = disminuye", fontsize=10.5)
        cb.outline.set_visible(False)

    fig.suptitle(
        f"{ind} — variación entre misiones (máscara {NOMBRE_METODO[metodo]})\n"
        "arriba: cambio bruto (incluye la iluminación común) · "
        "abajo: cambio relativo a la sesión",
        fontsize=12.5, x=0.01, ha="left", y=0.995)
    salida = rutas.figura(f"variacion_misiones_{ind}", metodo)
    fig.savefig(salida, dpi=150, bbox_inches="tight", facecolor=paleta.SUPERFICIE)
    plt.close(fig)
    print(f"  {salida.name}")


# --------------------------------------------------------------------------
# LaTeX
# --------------------------------------------------------------------------

def _num(v):
    s = f"{v:.4f}".replace(".", "{,}")
    return f"$-${s[1:]}" if v < 0 else s


def tabla_latex(df, ind, metodo):
    """longtable agrupada por planta. Los numeros se escriben desde el CSV, nunca a mano."""
    nombre = {"GNDVI": "GNDVI", "NDVI": "NDVI", "CI_RE": r"CI\textsubscript{RE}"}[ind]
    d = df[df.indice == ind].set_index(["planta", "mision"])
    cols = ["media", "mediana", "minimo", "maximo", "rango", "sd", "varianza", "p01", "p99"]

    L = [r"{\scriptsize",
         r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{longtable}{llrrrrrrrrr}",
         rf"\caption{{Estadística descriptiva de {nombre} por unidad experimental y misión, "
         rf"sobre todos los píxeles de la máscara {NOMBRE_METODO[metodo]} de producción.}}"
         rf"\label{{tab:desc_{ind.lower()}}}\\",
         r"\toprule",
         # encabezados en dos lineas: en una sola, "Extremos robustos" es mas
         # ancho que sus dos columnas y LaTeX ensancha p99 para que quepa.
         r" & & \multicolumn{2}{c}{\textbf{\shortstack{Tendencia\\central}}} & "
         r"\multicolumn{5}{c}{\textbf{\shortstack{Dispersión\\(extremos absolutos)}}} & "
         r"\multicolumn{2}{c}{\textbf{\shortstack{Extremos\\robustos}}} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}\cmidrule(lr){10-11}",
         r"\textbf{Unidad} & \textbf{M} & \textbf{Media} & \textbf{Mediana} & "
         r"\textbf{Mín} & \textbf{Máx} & \textbf{Rango} & \textbf{SD} & \textbf{Var.} & "
         r"\textbf{p01} & \textbf{p99} \\",
         r"\midrule", r"\endfirsthead",
         rf"\multicolumn{{11}}{{l}}{{\textit{{Continuación de la Tabla~\ref{{tab:desc_{ind.lower()}}}}}}}\\",
         r"\toprule",
         r"\textbf{Unidad} & \textbf{M} & \textbf{Media} & \textbf{Mediana} & "
         r"\textbf{Mín} & \textbf{Máx} & \textbf{Rango} & \textbf{SD} & \textbf{Var.} & "
         r"\textbf{p01} & \textbf{p99} \\",
         r"\midrule", r"\endhead",
         r"\bottomrule", r"\endfoot"]
    for k, p in enumerate(PLANTAS):
        etiq = p.replace("_", r"\_")
        for m in (1, 2, 3):
            fila = d.loc[(p, m)]
            celda_planta = rf"\multirow{{3}}{{*}}{{{etiq}}}" if m == 1 else ""
            # "\\*" en longtable prohibe el salto de pagina tras la fila: las tres
            # misiones de una planta nunca quedan partidas entre paginas.
            fin_fila = r" \\*" if m < 3 else r" \\"
            L.append(f"{celda_planta} & M{m} & " + " & ".join(_num(fila[c]) for c in cols) + fin_fila)
        if k < len(PLANTAS) - 1:
            L.append(r"\midrule[1.1pt]" if p == "planta_05" else r"\midrule")
    L += [r"\end{longtable}", r"}"]

    carpeta = rutas.tablas(metodo) / "latex"
    carpeta.mkdir(exist_ok=True)
    salida = carpeta / f"descriptivos_{ind}.tex"
    salida.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"  latex/{salida.name}")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    metodo = sys.argv[1] if len(sys.argv) > 1 else rutas.METODO_POR_DEFECTO
    print(f"Descriptivos por planta y mision  (mascara: {metodo})\n")

    df = descriptivos(metodo)
    verificar_contra_maestro(df, metodo)
    df.to_csv(rutas.tabla("descriptivos_mision", metodo), index=False)
    var = variaciones(df)
    var.to_csv(rutas.tabla("variacion_misiones", metodo), index=False)
    print(f"  descriptivos_mision.csv ({len(df)} filas), variacion_misiones.csv ({len(var)} filas)")

    print("\nFiguras y tablas LaTeX...")
    for ind in INDICES_TABLA:
        fig_heatmap_media_mediana(df, ind, metodo)
        tabla_latex(df, ind, metodo)
    for ind in INDICES_ELEGIDOS:
        fig_variacion(var, ind, metodo)

    print("\n--- media vs mediana (promedio de las 24 tomas) ---")
    print(df.groupby("indice")[["media", "mediana", "sd", "rango", "rango_p01_p99"]]
            .mean().round(4).to_string())

    print("\n--- delta comun a las 8 plantas (iluminacion + cambio compartido) ---")
    print(var.groupby(["indice", "estadistico", "transicion"]).delta_comun_8_plantas
             .first().round(4).unstack().to_string())

    print("\n--- delta relativo: plantas mas alejadas del cambio comun ---")
    for ind in INDICES_ELEGIDOS:
        s = var[(var.indice == ind) & (var.estadistico == "mediana")]
        for t in ("M1->M2", "M2->M3", "M1->M3"):
            u = s[s.transicion == t].sort_values("delta_relativo")
            print(f"  {ind} {t}: mas negativa {u.iloc[0].planta} {u.iloc[0].delta_relativo:+.4f} | "
                  f"mas positiva {u.iloc[-1].planta} {u.iloc[-1].delta_relativo:+.4f}")
