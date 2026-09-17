"""
06_estadisticas_avanzadas.py
=============================
Analisis estadistico que va MAS ALLA de la mediana por toma.

Por que existe este script: `indices_maestro.csv` resume cada toma en una
mediana + IQR. Eso oculta dos cosas importantes:

  1. La FORMA de la distribucion de pixeles dentro de cada foto (asimetria,
     colas, dispersion) -- que es donde aparecería un estres heterogeneo
     (unas hojas afectadas antes que otras) ANTES de que se mueva la mediana.
  2. DONDE vive la variacion: entre misiones (iluminacion), entre plantas
     (variedad/vigor/dosis) o dentro de la propia toma (ruido de pixel).
     Sin esa descomposicion no se puede decir si el dataset tiene o no
     capacidad de detectar un efecto de cadmio -- solo que "no se ve".

Lee los `<planta>_<visita>_<IND>_px.npy` (todos los pixeles validos de hoja,
~12.7 millones en GNDVI) que ya genera `05_lote_indices.py`, no el CSV
resumido.

Salidas (en salidas/):
    estadisticas_distribucion.csv    24 filas x ~18 estadisticos por indice
    est_distribuciones.png           violines: la dispersion real vs la mediana
    est_varianza_por_indice.png      descomposicion de varianza, 3 indices
    est_efecto_planta.png            GNDVI centrado por mision (sin iluminacion)
    est_dosis_respuesta.png          dosis vs indice, con intervalo de confianza
    est_potencia.png                 efecto minimo detectable vs n de replicas
    est_asimetria.png                asimetria por mision (evidencia de forma)

Paleta: los acentos del informe (moss/slate/rust) NO son seguros como paleta
de datos categorica -- moss vs slate dan Delta E=10.1 en vision normal (piso 15)
y moss vs rust colapsan a 3.8 bajo protanopia (piso 6). Se usa la paleta
categorica validada (azul/naranja) y gris para "residual", que no es una
categoria sino lo no explicado.

Requisitos: numpy, pandas, scipy, matplotlib
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas

PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]
INDICES = ["GNDVI", "NDVI", "CI_RE"]

# Diseno experimental (dato de campo, ver CLAUDE.md -- no esta en datos/)
DOSIS = {"planta_01": 0.0, "planta_02": 0.5, "planta_03": 1.0, "planta_04": 1.5,
         "planta_05": 3.0, "planta_06": 0.0, "planta_07": 1.5, "planta_08": 3.0}
VARIEDAD = {"planta_01": "Nacional", "planta_02": "Nacional", "planta_03": "Nacional",
            "planta_04": "Nacional", "planta_05": "Nacional",
            "planta_06": "CCN51", "planta_07": "CCN51", "planta_08": "CCN51"}

# --- paleta (validada con los checks de validate_palette.js) ---
C_NACIONAL = "#2a78d6"   # slot categorico 1
C_CCN51    = "#eb6834"   # slot categorico 2
C_MISION   = "#2a78d6"
C_PLANTA   = "#eb6834"
C_RESIDUAL = "#a8a69e"   # gris: "no explicado", no es una categoria mas
INK        = "#0b0b0b"
INK2       = "#52514e"
MUTED      = "#898781"
GRID       = "#e1e0d9"
SURFACE    = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "axes.grid": True, "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 11, "figure.dpi": 160,
})


# --------------------------------------------------------------------------
# PASO 6.1 - ESTADISTICOS DE DISTRIBUCION POR TOMA
# --------------------------------------------------------------------------

def cargar_pixeles(planta, visita, indice, metodo_mascara="espectral"):
    """
    Todos los pixeles validos de hoja de una toma, sin NaN.

    metodo_mascara selecciona el sufijo que usa 05_lote_indices.py al
    guardar estos archivos: "" para "espectral" (nombres sin cambios,
    compatibles con lo publicado), "<metodo>_" para "exg"/"sam2".
    """
    a = np.load(rutas.px(planta, visita, indice, metodo_mascara))
    return a[np.isfinite(a)]


def tabla_distribucion(indice="GNDVI", metodo_mascara="espectral"):
    """
    Una fila por toma con ~18 estadisticos de la distribucion de pixeles.

    Incluye percentiles bajos (p05/p10) a proposito: si el cadmio afectara
    primero a las hojas mas expuestas o mas viejas, la cola inferior se
    movería antes que la mediana. Es la comprobacion que la mediana sola
    no permite hacer.
    """
    filas = []
    for planta in PLANTAS:
        for visita in VISITAS:
            a = cargar_pixeles(planta, visita, indice, metodo_mascara)
            q = np.percentile(a, [5, 10, 25, 50, 75, 90, 95])
            filas.append({
                "planta": planta, "visita": visita,
                "variedad": VARIEDAD[planta], "dosis_ug_L": DOSIS[planta],
                "n_pixeles": a.size,
                "media": a.mean(), "mediana": q[3], "sd": a.std(ddof=1),
                "p05": q[0], "p10": q[1], "p25": q[2],
                "p75": q[4], "p90": q[5], "p95": q[6],
                "iqr": q[4] - q[2], "rango_p10_p90": q[5] - q[1],
                "asimetria": stats.skew(a), "curtosis": stats.kurtosis(a),
                "mad": np.median(np.abs(a - q[3])),
                "cv": a.std(ddof=1) / a.mean(),
            })
    return pd.DataFrame(filas)


def descomponer_varianza(indice, metodo_mascara="espectral"):
    """
    Reparte la varianza de las 24 medianas en tres componentes.

    Diseno cruzado 8 plantas x 3 misiones SIN replicacion, asi que la
    interaccion planta x mision no se puede separar del error: van juntas
    como "residual". Ese residual es la escala de ruido contra la que hay
    que comparar cualquier efecto de tratamiento.

    Devuelve (pct_mision, pct_planta, pct_residual, sd_residual).
    """
    med = []
    for planta in PLANTAS:
        for visita in VISITAS:
            a = cargar_pixeles(planta, visita, indice, metodo_mascara)
            med.append({"planta": planta, "visita": visita, "med": np.median(a)})
    d = pd.DataFrame(med)
    g = d.med.mean()

    ss_mis = sum(len(PLANTAS) * (m - g) ** 2 for m in d.groupby("visita").med.mean())
    ss_pla = sum(len(VISITAS) * (m - g) ** 2 for m in d.groupby("planta").med.mean())
    ss_tot = ((d.med - g) ** 2).sum()
    ss_res = ss_tot - ss_mis - ss_pla
    gl_res = (len(PLANTAS) - 1) * (len(VISITAS) - 1)
    return (100 * ss_mis / ss_tot, 100 * ss_pla / ss_tot,
            100 * ss_res / ss_tot, np.sqrt(ss_res / gl_res))


def metricas_referencia(indice="GNDVI", n_max=60000, metodo_mascara="espectral"):
    """
    Tres metricas que comparan cada planta contra los CONTROLES de su misma
    mision, o miden consistencia entre visitas. Complementan a la mediana
    porque no dependen de la escala del indice.

    - Distancia de Wasserstein: cuanto habria que "mover" la distribucion de
      la planta para que coincida con la del control. En unidades del propio
      indice. Compara las distribuciones ENTERAS, no solo su centro.
    - d de Cohen: la diferencia de medias expresada en desviaciones estandar.
      Sirve para juzgar si una diferencia es grande o chica sin conocer la
      escala. Convencion habitual: <0.2 despreciable, 0.2-0.5 chica,
      0.5-0.8 media, >0.8 grande.
    - ICC (correlacion intraclase): que fraccion de la variacion total esta
      ENTRE plantas y no entre visitas de la misma planta. Es una medida de
      repetibilidad: 1 = medir la misma planta 3 veces da lo mismo.
    """
    rng = np.random.default_rng(0)

    def px(p, v):
        a = cargar_pixeles(p, v, indice, metodo_mascara)
        return rng.choice(a, n_max, replace=False) if a.size > n_max else a

    filas = []
    for visita in VISITAS:
        ref = np.concatenate([px(c, visita) for c in ("planta_01", "planta_06")])
        for planta in PLANTAS:
            a = px(planta, visita)
            sp = np.sqrt(((a.size - 1) * a.var(ddof=1) + (ref.size - 1) * ref.var(ddof=1))
                         / (a.size + ref.size - 2))
            filas.append({"planta": planta, "visita": visita,
                          "variedad": VARIEDAD[planta], "dosis_ug_L": DOSIS[planta],
                          "wasserstein": stats.wasserstein_distance(a, ref),
                          "cohen_d": (a.mean() - ref.mean()) / sp})
    return pd.DataFrame(filas)


def icc(tabla):
    """
    ICC(1) sobre una tabla plantas x visitas. Mide repetibilidad.

    Se reporta dos veces a proposito: con los valores crudos y con los
    valores centrados por mision. La diferencia entre ambos es exactamente
    cuanta repetibilidad se pierde por el efecto de iluminacion.
    """
    g = tabla.values.mean()
    k, n = tabla.shape
    msb = n * ((tabla.mean(axis=1) - g) ** 2).sum() / (k - 1)
    msw = ((tabla.sub(tabla.mean(axis=1), axis=0)) ** 2).values.sum() / (k * (n - 1))
    return (msb - msw) / (msb + (n - 1) * msw)


def efecto_minimo_detectable(sd_residual, n_por_grupo, potencia=0.80, alfa=0.05):
    """
    Diferencia mas chica que un t-test de dos muestras detectaria con la
    potencia pedida, dado el ruido observado. Es la forma honesta de decir
    "que tan grande tendria que ser el efecto del cadmio para que este
    diseno lo viera".
    """
    gl = 2 * (n_por_grupo - 1)
    return ((stats.t.ppf(1 - alfa / 2, gl) + stats.t.ppf(potencia, gl))
            * sd_residual * np.sqrt(2 / n_por_grupo))


# --------------------------------------------------------------------------
# PASO 6.2 - FIGURAS
# --------------------------------------------------------------------------

def fig_distribuciones(df, indice="GNDVI", salida=None, metodo_mascara="espectral"):
    """
    Violines de los ~500 mil pixeles de cada toma, una panel por mision.

    El mensaje: la banda gris (todo el rango de medianas entre las 8 plantas)
    es MAS ANGOSTA que un solo violin. Es decir, la diferencia entre plantas
    -- lo que este estudio quiere medir -- es mas chica que la variacion de
    hoja a hoja dentro de una sola foto.
    """
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True)
    lo, hi = df.mediana.min(), df.mediana.max()

    for ax, visita in zip(axes, VISITAS):
        sub = df[df.visita == visita].set_index("planta")
        datos = [cargar_pixeles(p, visita, indice, metodo_mascara) for p in PLANTAS]
        # submuestreo solo para dibujar: el KDE de 500k puntos es identico
        datos = [d if d.size < 40000 else np.random.default_rng(0).choice(d, 40000, replace=False)
                 for d in datos]

        ax.axhspan(lo, hi, color=MUTED, alpha=0.18, zorder=0, lw=0)
        vp = ax.violinplot(datos, positions=range(len(PLANTAS)), widths=0.85,
                           showextrema=False, showmedians=False)
        for cuerpo, p in zip(vp["bodies"], PLANTAS):
            cuerpo.set_facecolor(C_NACIONAL if VARIEDAD[p] == "Nacional" else C_CCN51)
            cuerpo.set_alpha(0.55)
            cuerpo.set_edgecolor("none")
        ax.scatter(range(len(PLANTAS)), [sub.loc[p, "mediana"] for p in PLANTAS],
                   s=16, color=INK, zorder=3, label="mediana")

        ax.set_xticks(range(len(PLANTAS)))
        ax.set_xticklabels([p.replace("planta_", "") for p in PLANTAS], fontsize=8)
        ax.set_title(f"Misión {VISITAS.index(visita)+1} · {visita}", color=INK2)
        ax.set_xlabel("planta")
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel(f"{indice} (todos los píxeles de hoja)")
    axes[0].set_ylim(0.0, 1.0)   # recorta espacio muerto: no hay masa bajo 0
    axes[0].annotate(
        f"banda gris = rango completo\nde las 8 medianas ({hi-lo:.3f})",
        xy=(0.02, (lo + hi) / 2), xycoords=("axes fraction", "data"),
        xytext=(0.03, 0.90), textcoords="axes fraction",
        fontsize=7.5, color=INK2,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Patch(facecolor=C_NACIONAL, alpha=0.55, label="Nacional"),
        Patch(facecolor=C_CCN51, alpha=0.55, label="CCN51"),
        Line2D([], [], marker="o", ls="", color=INK, ms=4, label="mediana de la toma"),
    ], loc="lower center", ncol=3, frameon=False, fontsize=8,
        bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"La mediana resume una distribución muy ancha — {indice}",
                 y=0.99, fontsize=11.5)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    if salida:
        fig.savefig(salida)
    plt.close(fig)
    return fig


def fig_varianza(salida=None, metodo_mascara="espectral"):
    """
    Descomposicion de varianza para los 3 indices, en barras apiladas.

    Es la justificacion CUANTITATIVA de por que GNDVI es el indice principal:
    concentra la mayor parte de su varianza en el componente "entre plantas"
    (la señal que interesa), mientras que en CI_RE ese componente es el mas
    chico y domina el residual (ruido).
    """
    comp = {ind: descomponer_varianza(ind, metodo_mascara) for ind in INDICES}
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    y = np.arange(len(INDICES))

    for i, ind in enumerate(INDICES):
        mis, pla, res, _ = comp[ind]
        izq = 0
        for val, color, etiq in [(pla, C_PLANTA, "entre plantas"),
                                 (mis, C_MISION, "entre misiones"),
                                 (res, C_RESIDUAL, "residual")]:
            ax.barh(i, val, left=izq, height=0.55, color=color,
                    edgecolor=SURFACE, linewidth=2,
                    label=etiq if i == 0 else None)
            # etiqueta directa: obligatoria, el gris queda bajo 3:1 de contraste
            if val > 7:
                ax.text(izq + val / 2, i, f"{val:.0f}%", ha="center", va="center",
                        fontsize=8.5, color="white" if color != C_RESIDUAL else INK,
                        fontweight="medium")
            izq += val

    ax.set_yticks(y)
    ax.set_yticklabels(["GNDVI", "NDVI", "CI$_{RE}$"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de la varianza total de las 24 medianas")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3,
              frameon=False, fontsize=8.5)
    ax.set_title("Dónde vive la variación de cada índice", loc="left")
    fig.tight_layout()
    if salida:
        fig.savefig(salida)
    plt.close(fig)
    return comp


def fig_efecto_planta(df, salida=None):
    """
    GNDVI de cada toma menos la media de SU mision.

    Restar la media de la mision elimina el efecto de iluminacion, que ya se
    verifico que es comun a las 8 plantas (mismo techo, misma sesion). Lo que
    queda es la diferencia entre plantas, limpia. Los 3 puntos por planta son
    las 3 visitas: si quedan juntos, la diferencia es estable y real.
    """
    d = df.copy()
    d["centrado"] = d.mediana - d.groupby("visita").mediana.transform("mean")
    orden = d.groupby("planta").centrado.mean().sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ax.axvline(0, color="#c3c2b7", lw=1.2, zorder=1)

    for i, planta in enumerate(orden):
        sub = d[d.planta == planta]
        color = C_NACIONAL if VARIEDAD[planta] == "Nacional" else C_CCN51
        ax.plot([sub.centrado.min(), sub.centrado.max()], [i, i],
                color=color, lw=1.4, alpha=0.45, zorder=2, solid_capstyle="round")
        ax.scatter(sub.centrado, [i] * len(sub), s=34, color=color,
                   edgecolor=SURFACE, linewidth=1.4, zorder=3)
        ax.scatter([sub.centrado.mean()], [i], s=95, marker="|",
                   color=INK, zorder=4, linewidth=1.6)

    ax.set_yticks(range(len(orden)))
    ax.set_yticklabels([f"{p.replace('planta_','pl. ')}  ·  {DOSIS[p]:g} µg/L"
                        for p in orden], fontsize=8.5)
    ax.set_xlabel("GNDVI centrado por misión  (toma − media de su misión)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Diferencias entre plantas, con el efecto de iluminación removido",
                 loc="left")

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=C_NACIONAL, ms=6, label="Nacional"),
        Line2D([], [], marker="o", ls="", color=C_CCN51, ms=6, label="CCN51"),
        Line2D([], [], marker="|", ls="", color=INK, ms=9, label="media de las 3 visitas"),
    ], loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    if salida:
        fig.savefig(salida)
    plt.close(fig)
    return d


def fig_dosis_respuesta(d, salida=None):
    """
    Dosis de Cd vs GNDVI centrado, por variedad, con el intervalo de
    confianza de la correlacion.

    El punto de esta figura NO es la linea de tendencia: es el ancho del
    intervalo. Con n=5 el IC95% de r va de -0.92 a +0.83, o sea que el dato
    es compatible tanto con un efecto fuerte negativo como con uno fuerte
    positivo. No es que el cadmio "no tenga efecto"; es que este diseno no
    puede distinguir un caso del otro.
    """
    prom = d.groupby(["planta", "variedad", "dosis_ug_L"]).centrado.mean().reset_index()

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.axhline(0, color="#c3c2b7", lw=1.2)

    txt = []
    for var, color in [("Nacional", C_NACIONAL), ("CCN51", C_CCN51)]:
        sub = prom[prom.variedad == var].sort_values("dosis_ug_L")
        ax.scatter(sub.dosis_ug_L, sub.centrado, s=70, color=color,
                   edgecolor=SURFACE, linewidth=1.6, zorder=3, label=var)
        n = len(sub)
        r, p = stats.pearsonr(sub.dosis_ug_L, sub.centrado)
        if n > 3:
            b, a0 = np.polyfit(sub.dosis_ug_L, sub.centrado, 1)
            xs = np.linspace(-0.15, 3.15, 50)
            ax.plot(xs, a0 + b * xs, color=color, lw=1.6, alpha=0.5, zorder=2)
            z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
            lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
            txt.append(f"{var} (n={n}):  r = {r:+.2f}   IC 95% [{lo:+.2f}, {hi:+.2f}]   p = {p:.2f}")
        else:
            txt.append(f"{var} (n={n}):  r = {r:+.2f}   IC no estimable con n=3")

    for p_ in prom.itertuples():
        ax.annotate(p_.planta.replace("planta_", ""), (p_.dosis_ug_L, p_.centrado),
                    textcoords="offset points", xytext=(7, -3),
                    fontsize=7.5, color=MUTED)

    ax.set_xlabel("dosis de cadmio insertada en tierra-raíz (µg/L)")
    ax.set_ylabel("GNDVI centrado por misión")
    ax.set_xlim(-0.25, 3.35)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Relación dosis–respuesta: el intervalo cubre casi todo el rango posible",
                 loc="left", fontsize=10.5)
    ax.text(0.0, -0.235, "\n".join(txt), transform=ax.transAxes, fontsize=8,
            color=INK2, family="monospace", va="top")
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    if salida:
        fig.savefig(salida)
    plt.close(fig)


def fig_potencia(sd_residual, salida=None):
    """
    Efecto minimo detectable en funcion del numero de plantas por grupo.

    Traduce el ruido observado a una recomendacion concreta de diseno: con
    cuantas plantas por dosis habria que repetir el experimento para que un
    efecto del tamaño del observado fuera distinguible del ruido.
    """
    ns = np.arange(2, 41)
    mde = np.array([efecto_minimo_detectable(sd_residual, n) for n in ns])

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(ns, mde, color=C_NACIONAL, lw=2, zorder=3)

    referencias = [(0.037, "brecha entre variedades (0.037)", C_CCN51),
                   (0.010, "efecto de dosis observado (0.010)", MUTED)]
    for val, etiq, color in referencias:
        ax.axhline(val, color=color, lw=1.3, ls="--", zorder=2)
        n_nec = next((n for n, m in zip(ns, mde) if m <= val), None)
        if n_nec:
            ax.scatter([n_nec], [val], s=55, color=color, zorder=4,
                       edgecolor=SURFACE, linewidth=1.5)
            ax.annotate(f"{etiq}\n→ {n_nec} plantas por grupo",
                        (n_nec, val), textcoords="offset points", xytext=(9, 9),
                        fontsize=8, color=INK2)
        else:
            ax.annotate(f"{etiq}\n→ más de 40 plantas por grupo",
                        (38, val), textcoords="offset points", xytext=(-6, 8),
                        fontsize=8, color=INK2, ha="right")

    ax.scatter([2], [efecto_minimo_detectable(sd_residual, 2)], s=70,
               color=INK, zorder=5, marker="X")
    ax.annotate("diseño actual\n(2 controles)", (2, efecto_minimo_detectable(sd_residual, 2)),
                textcoords="offset points", xytext=(12, 2), fontsize=8, color=INK)

    ax.set_xlabel("plantas por grupo")
    ax.set_ylabel("efecto mínimo detectable (GNDVI)")
    ax.set_ylim(0, efecto_minimo_detectable(sd_residual, 2) * 1.15)
    ax.set_title("Cuántas réplicas harían falta, dado el ruido medido", loc="left")
    fig.tight_layout()
    if salida:
        fig.savefig(salida)
    plt.close(fig)


def fig_asimetria(df, salida=None):
    """
    Asimetria de la distribucion de pixeles, por toma, agrupada por mision.

    Evidencia INDEPENDIENTE del efecto de iluminacion: la forma de la
    distribucion cambia de signo entre la Mision 1 y las Misiones 2-3 en las
    8 plantas a la vez. Un cambio fisiologico real no se sincronizaria asi
    entre plantas con tratamientos distintos; un cambio en el tipo de luz si.
    """
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.axhline(0, color="#c3c2b7", lw=1.2)

    for j, visita in enumerate(VISITAS):
        sub = df[df.visita == visita]
        x = np.full(len(sub), j) + np.linspace(-0.17, 0.17, len(sub))
        colores = [C_NACIONAL if VARIEDAD[p] == "Nacional" else C_CCN51
                   for p in sub.planta]
        ax.scatter(x, sub.asimetria, s=52, c=colores, edgecolor=SURFACE,
                   linewidth=1.4, zorder=3)
        ax.plot([j - 0.30, j + 0.30], [sub.asimetria.mean()] * 2,
                color=INK, lw=2, zorder=4)

    ax.set_xticks(range(len(VISITAS)))
    ax.set_xticklabels([f"Misión {i+1}\n{v}" for i, v in enumerate(VISITAS)])
    ax.set_ylabel("asimetría de la distribución de píxeles")
    ax.grid(axis="x", visible=False)
    ax.set_title("La forma de la distribución cambia por misión, no por planta",
                 loc="left")

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=C_NACIONAL, ms=6, label="Nacional"),
        Line2D([], [], marker="o", ls="", color=C_CCN51, ms=6, label="CCN51"),
        Line2D([], [], color=INK, lw=2, label="media de la misión"),
    ], frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    if salida:
        fig.savefig(salida)
    plt.close(fig)


# --------------------------------------------------------------------------
# PASO 6.3 - ORQUESTADOR
# --------------------------------------------------------------------------

if __name__ == "__main__":
    metodo_mascara = sys.argv[1] if len(sys.argv) > 1 else rutas.METODO_POR_DEFECTO

    print("=" * 64)
    print(f"Estadisticas avanzadas sobre los pixeles de hoja  (mascara: {metodo_mascara})")
    print("=" * 64)

    df = tabla_distribucion("GNDVI", metodo_mascara)
    todas = pd.concat([tabla_distribucion(i, metodo_mascara).assign(indice=i) for i in INDICES])
    todas.to_csv(rutas.tabla("estadisticas_distribucion", metodo_mascara), index=False)
    print(f"\nCSV: estadisticas_distribucion.csv [{metodo_mascara}]  ({len(todas)} filas, "
          f"{todas.n_pixeles.sum():,} pixeles resumidos)")

    print("\n--- Descomposicion de varianza ---")
    comp = fig_varianza(rutas.figura("est_varianza_por_indice", metodo_mascara), metodo_mascara)
    for ind, (mis, pla, res, sd) in comp.items():
        print(f"  {ind:6s}: mision {mis:5.1f}%   planta {pla:5.1f}%   "
              f"residual {res:5.1f}%   (SD residual = {sd:.4f})")
    sd_res = comp["GNDVI"][3]

    print("\n--- Dispersion intra-toma vs diferencias entre plantas (GNDVI) ---")
    rango = df.mediana.max() - df.mediana.min()
    print(f"  SD dentro de una sola foto (promedio) : {df.sd.mean():.4f}")
    print(f"  Rango completo de las 8 medianas      : {rango:.4f}")
    print(f"  -> la variacion de hoja a hoja DENTRO de una foto es "
          f"{df.sd.mean()/rango:.2f}x el rango entre plantas")

    print("\n--- Efecto minimo detectable (80% potencia, alfa=0.05) ---")
    for n in (2, 5, 10, 27):
        print(f"  n={n:3d} plantas/grupo -> {efecto_minimo_detectable(sd_res, n):.4f}")

    print("\n--- Metricas de referencia contra los controles ---")
    ref = metricas_referencia("GNDVI", metodo_mascara=metodo_mascara)
    ref.to_csv(rutas.tabla("metricas_referencia", metodo_mascara), index=False)
    r = ref.groupby("planta")[["wasserstein", "cohen_d"]].mean().sort_values("cohen_d")
    for p, row in r.iterrows():
        print(f"  {p}: Wasserstein={row.wasserstein:.3f}  d de Cohen={row.cohen_d:+.3f}")

    cruda = df.pivot(index="planta", columns="visita", values="mediana")
    d2 = df.copy()
    d2["centrado"] = d2.mediana - d2.groupby("visita").mediana.transform("mean")
    cent = d2.pivot(index="planta", columns="visita", values="centrado")
    print(f"\n  ICC crudo = {icc(cruda):.3f}   |   ICC sin efecto de misión = {icc(cent):.3f}")

    print("\n--- Generando figuras ---")
    fig_distribuciones(df, "GNDVI", rutas.figura("est_distribuciones", metodo_mascara), metodo_mascara)
    d = fig_efecto_planta(df, rutas.figura("est_efecto_planta", metodo_mascara))
    fig_dosis_respuesta(d, rutas.figura("est_dosis_respuesta", metodo_mascara))
    fig_potencia(sd_res, rutas.figura("est_potencia", metodo_mascara))
    fig_asimetria(df, rutas.figura("est_asimetria", metodo_mascara))
    for f in ["est_distribuciones", "est_varianza_por_indice", "est_efecto_planta",
              "est_dosis_respuesta", "est_potencia", "est_asimetria"]:
        print(f"  {rutas.figura(f, metodo_mascara)}")
    print("\nListo.")
