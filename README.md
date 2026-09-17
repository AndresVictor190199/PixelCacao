# Chlorophyll_Image_Analysis — mapa del framework

Índices de vegetación en cacao a partir de fotos multiespectrales proximales
(DJI Mavic 3M sobre escalera fija). 8 plantas × 3 visitas = 24 tomas.

Este archivo es el **punto de entrada**: qué hay, cómo se corre y en qué
orden. Para el manual operativo paso a paso (requisitos, tiempos, fallos
comunes) ver [GUIA_DE_USO.md](GUIA_DE_USO.md); para **qué significa cada
métrica, cómo se calcula y qué dio**, ver
[INFORME_METRICAS.md](INFORME_METRICAS.md); para el *porqué* de cada
decisión metodológica y el historial de problemas resueltos, `CLAUDE.md`.

---

## Cómo correr todo, de cero

```bash
cd pipeline

python ejecutar_pipeline.py            # 1. índices sobre las 24 tomas  (~3 min)
python 07_metricas_completas.py        # 2. los 8 índices + R² + Moran   (~3 min)
python 06_estadisticas_avanzadas.py    # 3. distribución, varianza, potencia
python 08_figuras_metricas.py          # 4. figuras de métricas
```

Los cuatro aceptan el método de máscara como argumento
(`python ejecutar_pipeline.py sam2`). Sin argumento usan
`rutas.METODO_POR_DEFECTO`, hoy **`exg`**.

Cada método escribe en **su propia carpeta**, así que correr uno nunca pisa
los resultados de otro.

---

## Los tres métodos de segmentación

Comparados en el script 12 contra una referencia de color independiente
(24 tomas, ver `salidas/segmentacion/tablas/evaluacion_mascaras.csv`):

| método | lona incorporada | pureza | rol |
|---|---|---|---|
| `espectral` | 11,2 % | 75,6 % | histórico — todo lo publicado hasta 2026-09 |
| **`exg`** | **0,01 %** | **98,8 %** | **este experimento** — píxeles de hoja |
| `sam2` | 3,8 % | 85,5 % | modelo por prompt, para trabajo futuro |

- **ExG** (exceso de verde, `(2G−R−B)/(R+G+B)` + Otsu sobre la foto RGB) es
  el método de este experimento: la lona azul cae del lado opuesto del cero
  respecto a la hoja, así que no se contamina con el fondo.
- **SAM2** (Meta, prompt de caja derivada de ExG) queda instalado y
  documentado como el **modelo por prompt para uso futuro**. No es peor
  modelo: contesta otra pregunta. Segmenta *el objeto planta*, así que
  rellena los huecos entre hojas con maceta, tierra y sombra. Es la opción
  correcta para **área de dosel o crecimiento**, no para promediar índices
  foliares. Pesos en `modelos/` (508 MB, no versionar).

---

## Estructura

```
Chlorophyll_Image_Analysis/
├── README.md                  este archivo
├── GUIA_DE_USO.md             manual operativo paso a paso
├── INFORME_METRICAS.md        qué mide cada métrica, cómo se calcula, qué dio
├── CLAUDE.md                  decisiones, problemas resueltos, historial
├── datos/                     ENTRADA: planta_XX/visita_YYYY-MM-DD/ (4 TIFF + JPG)
├── datos_crudos/              copias de la tarjeta SD      ◄ NO está en el repo
├── modelos/                   checkpoints de SAM2          ◄ NO está en el repo
├── entregables/               informes finales html/pdf
│   └── historial/             borradores conservados, no editar
└── pipeline/
    ├── rutas.py               ← ÚNICA fuente de rutas. Empezar leyendo esto.
    ├── ejecutar_pipeline.py   ← el que se corre para calcular índices
    ├── 01..14_*.py            librerías y análisis (ver tabla abajo)
    └── salidas/
        ├── cubos/             24 cubos de reflectancia    ◄ NO está en el repo
        ├── espectral/         ┐
        ├── exg/               ├ un juego idéntico por método:
        ├── sam2/              ┘   pixeles/ mapas/ tablas/ figuras/
        ├── segmentacion/      comparación ENTRE métodos
        │   ├── mascaras/      las 4 máscaras de cada toma (npz)
        │   ├── tablas/        evaluacion_mascaras.csv, iou_cruzada.csv
        │   └── figuras/       fig_mascaras_*.png, fig_exg_vs_sam2.png
        └── diagnostico/       salidas de test_diagnostico_completo.py
```

**El cubo de reflectancia no depende de la máscara**, por eso vive aparte y
se reutiliza: probar otro método de segmentación no vuelve a tocar los TIFF
crudos (que es lo más lento del pipeline, por el co-registro).

---

## Lo que NO viene en el repositorio

**Al clonar faltan tres carpetas.** No es un olvido: GitHub rechaza en el push
cualquier archivo individual de más de 100 MB, y estas lo superan holgadamente.
Quedan listadas en `.gitignore` con la misma explicación.

| carpeta que falta | tamaño | por qué no está | cómo conseguirla |
|---|---|---|---|
| `pipeline/salidas/cubos/` | 3,7 GB | 24 archivos de **154 MB cada uno** | **se regenera sola**: `python ejecutar_pipeline.py` (~15-20 min) |
| `modelos/` | 485 MB | archivos de **309 y 176 MB** | descarga pública (ver abajo) |
| `datos_crudos/` | 11 GB | 11 GB en un repo no es viable | **pedirla aparte** (solo si hace falta) |

**Ninguna hace falta para empezar a trabajar.** `datos/` —los TIFF de las 24
tomas— y todas las salidas ya calculadas (CSV, figuras, máscaras y los
`_px.npy`) sí están en el repositorio, así que esto corre recién clonado:

```bash
cd pipeline
python ejecutar_pipeline.py            # reconstruye los cubos + índices (~15-20 min)
python 07_metricas_completas.py        # y a partir de aquí, todo lo demás
python 06_estadisticas_avanzadas.py
python 08_figuras_metricas.py
python 17_descriptivos_mision.py
```

De esos, los scripts **06 y 17 ni siquiera necesitan los cubos** —leen los
`_px.npy`, que sí están versionados— y **08** solo lee tablas CSV ya
calculadas. El único que abre los cubos es **07**, porque recorre los 8
índices píxel a píxel; por eso conviene correr `ejecutar_pipeline.py` primero.

### Detalle de cada una

**`pipeline/salidas/cubos/`** — no hay que pedirla a nadie. Son los cubos de
pseudo-reflectancia que produce `01_preprocesamiento.py` a partir de los TIFF
de `datos/`. `ejecutar_pipeline.py` los escribe si no existen y los reutiliza
si ya están. **La primera corrida tarda ~15-20 min** porque tiene que hacer el
co-registro ECC banda por banda de las 24 tomas; una vez escritos los cubos,
las corridas siguientes bajan a ~2-3 min.

> **Antes de esa primera corrida hay que ajustar una ruta.** `exiftool` está
> hardcodeado en `01_preprocesamiento.py` (`EXIFTOOL_PATH`) apuntando a la
> máquina de Victor. En otro equipo hay que instalar
> [exiftool](https://exiftool.org/) y cambiar esa constante, o el
> preprocesamiento falla al leer los metadatos XMP de cada banda. Ver
> *Trampas conocidas* al final.

**`modelos/`** — solo hace falta para `metodo="sam2"`, que en este experimento
**no se usa**: el método elegido es ExG (ver la tabla de métodos más arriba).
Si se quiere correr SAM2 de todos modos, son los checkpoints
`sam2.1_hiera_small.pt` y `sam2.1_hiera_base_plus.pt` del repositorio oficial
de Meta ([facebookresearch/sam2](https://github.com/facebookresearch/sam2),
sección *Download Checkpoints*), colocados directamente dentro de `modelos/`.
Requieren además `torch` con CUDA cu128 — ver *Trampas conocidas* al final.

**`datos_crudos/`** — son las copias completas de la tarjeta SD de las cuatro
salidas de campo. **Las 24 tomas del experimento ya están en `datos/`**, así
que esta carpeta solo se necesita para revisar material que no entró en el
análisis. La única parte imprescindible —las 8 fotos RGB de la Misión 4 que
usa `16_color_rgb_misiones.py`— **sí está versionada**, en
`datos_crudos/Mision4_040822026/DJI_202608041126_001/`. Si hiciera falta el
resto, hay que pedírselo a Victor por disco externo o Drive y descomprimirlo
respetando esta estructura:

```
datos_crudos/
├── Mision1_07062026_end/
├── Mision2_07142026/
├── Mision3_07202026/
└── Mision4_040822026/
    ├── DJI_202608041126_001/   ← esta ya viene en el repo, no sobreescribir
    ├── DJI_202608041453_005/
    ├── DJI_202608041504_006/
    └── DJI_202608041511_007/
```

Las rutas se resuelven desde `pipeline/rutas.py`, así que basta con dejar las
carpetas en su sitio: no hay que tocar ningún script.

---

## Qué hace cada script

| script | rol | se corre solo |
|---|---|---|
| `rutas.py` | dónde vive cada archivo | no, lo importan los demás |
| `paleta.py` | mapas de color de las figuras de valores (secuencial / divergente) y color de texto por luminancia | no, lo importan 05 y 17 |
| `01_preprocesamiento.py` | TIFF crudo → cubo de pseudo-reflectancia (nivel de negro, saturación, co-registro ECC, normalización por ganancia/exposición/irradiancia) | no, librería |
| `02_mascara_e_indices.py` | los 8 índices + máscara espectral | no, librería |
| `05_lote_indices.py` | orquesta las 24 tomas, arma `indices_maestro.csv` | no, lo llama `ejecutar_pipeline` |
| `ejecutar_pipeline.py` | **punto de entrada de índices** | **sí** |
| `06_estadisticas_avanzadas.py` | distribución, varianza, potencia, Cohen, Wasserstein, ICC | **sí** |
| `07_metricas_completas.py` | una pasada: 8 índices × 24 tomas, R², incidencia/severidad, Moran | **sí** |
| `08_figuras_metricas.py` | figuras de métricas (consume el 07) | **sí** |
| `09_segmentacion.py` | GrabCut — evaluado y **descartado**, se conserva como registro | sí, opcional |
| `10_figura_explicativa.py` | figura didáctica sintética de las métricas | sí, opcional |
| `11_mascara_rgb.py` | ExG + SAM2 + registro RGB→MS | no, librería |
| `12_evaluacion_mascaras.py` | compara las 4 máscaras contra referencia de color | sí, opcional |
| `13_figuras_mascaras.py` | figuras de esa comparación | sí, opcional |
| `14_exg_vs_sam2.py` | ExG vs SAM2 aislados, con contorno | sí, opcional |
| `15_transferencia_mascara.py` | visualiza y audita el paso RGB→MS (homografía, alineación) | sí, opcional |
| `16_color_rgb_misiones.py` | colorimetría RGB de las **4** misiones (incluye M4, sin bandas MS): % verde, senescente, área foliar | sí, opcional |
| `17_descriptivos_mision.py` | media, mediana, mín, máx, rango, SD, varianza, p01/p99 por planta y misión; mapas de calor de media y mediana; variación entre misiones; tablas LaTeX del informe | **sí** (después del pipeline) |
| `test_diagnostico_completo.py` | diagnóstico de una toma (saturación, ROI, máscara) | sí, puntual |

No existen `03_` ni `04_`: eran las rutas de calibración a clorofila
absoluta (regresión de laboratorio / PROSPECT-D), descartadas antes de
escribirse. Ver `CLAUDE.md`.

---

## Trampas conocidas

- `datos/` es **hermana** de `pipeline/`, no subcarpeta. Usar `rutas.DATOS`,
  nunca una ruta relativa `"datos/..."`.
- Los scripts numerados no se pueden `import` normalmente (un módulo no
  puede empezar con dígito). Se cargan con el helper `_importar()` por ruta
  de archivo. `rutas.py` sí es importable directo.
- `exiftool` está hardcodeado en `01_preprocesamiento.py`
  (`C:\Users\vic_a\exiftool\exiftool.exe`) a propósito: el PATH del sistema
  dio problemas repetidos.
- SAM2 necesita `torch` con CUDA **cu128** (la RTX 5060 es Blackwell,
  sm_120; los builds cu121/cu124 no traen kernels para ella). Los imports de
  torch están dentro de la función, así que ExG y espectral funcionan sin
  torch instalado.
