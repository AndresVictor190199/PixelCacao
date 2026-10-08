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

Requisitos previos (una sola vez): las carpetas compartidas `datos_crudos/`,
`modelos/` y `cubos/` en su lugar (ver *Carpetas compartidas* abajo),
`exiftool` en la ruta de `01_preprocesamiento.py`, y `torch` cu128 + `sam2`
para el paso B1.

```powershell
cd pipeline

# A. Índices y métricas
python ejecutar_pipeline.py            # A1. índices sobre las 24 tomas  (~5 min; ~20 min si faltan los cubos)
python 07_metricas_completas.py        # A2. los 8 índices + R² + Moran   (~3.5 min)
python 06_estadisticas_avanzadas.py    # A3. distribución, varianza, potencia
python 08_figuras_metricas.py          # A4. figuras de métricas
python 17_descriptivos_mision.py       # A5. descriptivos por planta y misión

# B. Severidad foliar (ORDEN ESTRICTO)
python 22_ingesta_mision4.py                               # B1. fotos + máscaras SAM2 de la Misión 4  (~1 min, GPU)
python 19_severidad_color_submuestras.py --solo-severidad  # B2. severidad HSV + coordenadas S1-S4   (~3 min)
python 20_severidad_lineabase.py                           # B3. severidad CIELAB vs línea base M1   (~4 min)
python 21_severidad_gndvi_lineabase.py                     # B4. severidad GNDVI vs mediana M1       (~3 min)
```

Todo junto tarda ~21 min con los cubos ya calculados. Dependencias que
fijan el orden:

- **22 → 19**: el 19 necesita las fotos y los `.npz` de la Misión 4 que crea
  el 22 (sin él, el 19 corre igual pero solo con M1-M3).
- **19 → 20 y 21**: los dos leen las coordenadas S1-S4 de
  `salidas/severidad_color/tablas/severidad_color_submuestras.csv`, que
  **no está versionado** y solo lo produce el 19.
- **A1 → 21**: el 21 calcula GNDVI desde los cubos.
- `--solo-severidad` salta la Parte 1 del 19 (exporta ~640 PNG/TIF de todas
  las capas `.npz` a `salidas/segmentacion_visual/`, que nadie más usa).
- **No hace falta el 12**: las máscaras de M1-M3 ya vienen en el repo. Si se
  re-corre, tiene que ir **antes** del 22.
- **El 18 va aparte**: es interactivo (hay que dibujar 8 cajas con el mouse
  sobre cada planta) y no alimenta a ningún otro script.
- Los 19, 20 y 21 **vacían sus carpetas de salida** antes de escribir.

Los scripts A aceptan el método de máscara como argumento
(`python ejecutar_pipeline.py sam2`). Sin argumento usan
`rutas.METODO_POR_DEFECTO`, hoy **`exg`**. Los scripts B usan por defecto la
capa `prod_sam2` de los `.npz` (cambiable con `--capa prod_exg`).

Cada método escribe en **su propia carpeta**, así que correr uno nunca pisa
los resultados de otro.

---

## Carpetas compartidas (V1 / V2)

En esta máquina el proyecto vive en dos copias del repositorio (`V1/` en
`main`, `V2/` en `Gissel_Davila`). Las tres carpetas pesadas que no se
versionan están **una sola vez**, al lado de las dos copias:

```
Chlorophyll_Image_Analysis/
├── datos_crudos/   10.5 GB  tarjeta SD de las 4 misiones
├── modelos/        485 MB   checkpoints de SAM2
├── cubos/          3.7 GB   cubos de pseudo-reflectancia
├── V1/   (main)
└── V2/   (Gissel_Davila)
```

Dentro de cada copia hay un **junction** de Windows con el nombre de
siempre (`datos_crudos/`, `modelos/`, `pipeline/salidas/cubos/`) que apunta
a la carpeta compartida, así que **ningún script cambia**: `rutas.py` sigue
resolviendo las mismas rutas. Git atraviesa los junctions como carpetas
normales.

Para recrearlos en otra copia (PowerShell, desde la raíz de esa copia):

```powershell
New-Item -ItemType Junction -Path datos_crudos           -Target (Resolve-Path ..\datos_crudos)
New-Item -ItemType Junction -Path modelos                -Target (Resolve-Path ..\modelos)
New-Item -ItemType Junction -Path pipeline\salidas\cubos -Target (Resolve-Path ..\cubos)
```

**No correr `ejecutar_pipeline.py` en V1 y V2 a la vez**: los dos escriben
en la misma carpeta de cubos si falta alguno.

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
├── datos/                     ENTRADA: planta_XX/visita_YYYY-MM-DD/ (4 TIFF + JPG;
│                              la visita 2026-08-04 solo trae JPG, la crea el 22)
├── datos_crudos/              copias de la tarjeta SD      ◄ NO está en el repo (junction)
├── modelos/                   checkpoints de SAM2          ◄ NO está en el repo (junction)
├── entregables/               informes finales html/pdf
│   └── historial/             borradores conservados, no editar
└── pipeline/
    ├── rutas.py               ← ÚNICA fuente de rutas. Empezar leyendo esto.
    ├── ejecutar_pipeline.py   ← el que se corre para calcular índices
    ├── 01..14_*.py            librerías y análisis (ver tabla abajo)
    └── salidas/
        ├── cubos/             24 cubos de reflectancia    ◄ NO está en el repo (junction)
        ├── espectral/         ┐
        ├── exg/               ├ un juego idéntico por método:
        ├── sam2/              ┘   pixeles/ mapas/ tablas/ figuras/
        ├── segmentacion/      comparación ENTRE métodos
        │   ├── mascaras/      las 4 máscaras de cada toma (npz); M4 la agrega el 22
        │   ├── tablas/        evaluacion_mascaras.csv, iou_cruzada.csv
        │   └── figuras/       fig_mascaras_*.png, fig_exg_vs_sam2.png
        ├── severidad_color/              script 19   ◄ NO está en el repo (se regenera)
        ├── severidad_lineabase_m1/       script 20   tablas/ figuras/ mapas/ submuestras/
        ├── severidad_gndvi_lineabase_m1/ script 21     submuestras_cuarteo/, todo por grupo
        ├── submascaras/                  script 18   caja_01/ … caja_08/ + cajas_*.json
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

> En esta máquina las tres ya están en las carpetas compartidas al lado de
> `V1/` y `V2/` (ver *Carpetas compartidas*). Lo que sigue aplica a un clon
> nuevo en otro equipo.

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
| `18_extraer_submascaras.py` | recorta 8 cajas dibujadas a mano (`cv2.selectROI`) sobre los mapas GNDVI de `exg/mapas`; la caja de M1 se reaplica en M2-M3. Cajas en `cajas_<planta>.json`; `--recalibrar` las vuelve a pedir | sí, opcional e **interactivo** |
| `19_severidad_color_submuestras.py` | severidad por color HSV (sano / clorosis / necrosis) sobre la capa `prod_sam2`: global (nivel 1) + 4 submuestras circulares **dirigidas al daño** (nivel 2). Escribe el CSV de coordenadas que leen 20 y 21 | **sí** (B2, después del 22) |
| `20_severidad_lineabase.py` | severidad por color en **CIELAB** contra los centroides de la M1 de cada planta (ΔE al más cercano); rarefacción a N constante por grupo, cuarteo Q1-Q4, salidas separadas Nacional / CCN51 | **sí** (B3, después del 19) |
| `21_severidad_gndvi_lineabase.py` | severidad por **GNDVI** = % de píxeles bajo la mediana de la M1 de su planta (M1 = 50 % por definición); GNDVI del cubo; rarefacción y cuarteo como el 20; omite M4 (sin NIR) | **sí** (B4, después del 19 y de A1) |
| `22_ingesta_mision4.py` | copia las 8 fotos RGB de la Misión 4 a `datos/` y genera su `.npz` con SAM2 sobre la foto nativa (5280×3956); `prod_sam2` = SAM2 − lona − V<30 | **sí** (B1, necesita GPU y `modelos/`) |
| `test_diagnostico_completo.py` | diagnóstico de una toma (saturación, ROI, máscara) | sí, puntual |

No existen `03_` ni `04_`: eran las rutas de calibración a clorofila
absoluta (regresión de laboratorio / PROSPECT-D), descartadas antes de
escribirse. Tampoco `23_` ni `24_` (líneas base absolutas, eliminadas el
2026-09-30). Ver `CLAUDE.md`.

### Cómo leer las salidas de severidad (19-21)

- **Nivel 1 (`Severidad_Global`)** es la única cifra por planta: píxeles
  dañados / píxeles de la máscara completa × 100. Es lo que grafican las
  figuras generales.
- **Nivel 2 (S1-S4)** son círculos **dirigidos al daño**: están sesgados
  hacia arriba por construcción. Describen la intensidad de la lesión, no a
  la planta; nunca promediarlos como severidad de la planta.
- **20 y 21 se leen como cambio respecto a la M1 de la misma planta**
  (`N1_Cambio_vs_M1_pts`). Cada planta tiene su propia regla, así que las
  severidades absolutas no se comparan entre plantas.
- **Rarefacción**: 20 y 21 submuestrean al azar (semilla fija) cada máscara
  hasta el N de la más chica **de su grupo** (Nacional / CCN51). Iguala el
  tamaño de muestra, no cambia lo que se estima (error estándar ~0.07 pts).
- **Cuarteo**: la máscara se parte en Q1-Q4 por la cruz que pasa por su
  centroide **en cada toma**. Mide heterogeneidad dentro de la planta; los
  cuadrantes **no** son la misma zona física entre misiones.
- **M4 es solo RGB** (sin NIR, máscara en marco nativo): entra al 19 y al 20,
  el 21 la omite. Comparable en tendencia, no al decimal.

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
