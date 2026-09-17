# Guía de uso — cómo correr el framework

Manual operativo paso a paso. Para el mapa de qué es cada carpeta ver
[README.md](README.md); para el *porqué* de cada decisión metodológica,
`CLAUDE.md`.

---

## 0. Antes de empezar (una sola vez)

Esto ya está instalado y verificado en esta máquina. La lista está aquí por
si algún día hay que reinstalar o pasar el proyecto a otro equipo.

| requisito | versión instalada | para qué |
|---|---|---|
| Python | 3.14.5 (Windows nativo, **no** WSL) | todo |
| numpy, pandas, scipy | 2.4.6 / — / — | cálculo y tablas |
| opencv-python | 5.0.0.93 | co-registro, morfología, máscaras |
| scikit-image | 0.26.0 | umbral de Otsu |
| matplotlib, Pillow, tifffile | — | figuras y lectura de imágenes |
| exiftool | ruta fija en `01_preprocesamiento.py` | metadatos XMP de cada banda |
| **solo para SAM2** ↓ | | |
| torch | 2.11.0**+cu128** | red neuronal en GPU |
| torchvision | 0.26.0+cu128 | transformaciones de imagen |
| sam2 | 1.1.0 (desde PyPI) | el modelo |
| checkpoints | `modelos/*.pt` (508 MB) | los pesos entrenados |

**Nota sobre CUDA**: la GPU de esta máquina es una RTX 5060 Laptop
(arquitectura Blackwell, compute capability 12.0). Los builds comunes de
PyTorch (cu121, cu124) **no** traen kernels para esa arquitectura — hay que
instalar específicamente el build **cu128**. No hace falta instalar el CUDA
Toolkit de NVIDIA por separado: el wheel de PyTorch trae su propio runtime.

**Los métodos `espectral` y `exg` no necesitan torch ni GPU.** Solo `sam2`.

### Comprobar que el entorno está sano

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Debe imprimir `2.11.0+cu128 True`. Si dice `False`, la GPU no se está
detectando y solo funcionarán `espectral` y `exg`.

---

## 1. Correr el framework completo

Abrir la terminal de VS Code con `` Ctrl + ` ``. Debe quedar parada en
`pipeline/`; si no:

```powershell
cd pipeline
```

Después, los cuatro comandos **en este orden**:

```powershell
python ejecutar_pipeline.py            # 1. índices sobre las 24 tomas
python 07_metricas_completas.py        # 2. los 8 índices + R² + Moran
python 06_estadisticas_avanzadas.py    # 3. varianza, potencia, Cohen, ICC
python 08_figuras_metricas.py          # 4. figuras de métricas
```

Sin argumento, los cuatro usan el método de máscara por defecto (**ExG**).
No hay que escribir nada más.

`ejecutar_pipeline.py` también se puede lanzar con el botón **▶ Run** de
VS Code — hace exactamente lo mismo.

### Cuánto tarda cada paso

| paso | tiempo | necesita GPU |
|---|---|---|
| `ejecutar_pipeline.py` | ~2-3 min (ExG) · ~2-3 min (SAM2) | solo con `sam2` |
| `07_metricas_completas.py` | ~2-3 min | solo con `sam2` |
| `06_estadisticas_avanzadas.py` | segundos | no |
| `08_figuras_metricas.py` | segundos | no |

La primera vez que se corre sobre datos nuevos, `ejecutar_pipeline.py` tarda
bastante más (~15-20 min) porque tiene que construir los cubos de
reflectancia desde los TIFF crudos, que incluye el co-registro banda a banda.
Después esos cubos quedan cacheados en `salidas/cubos/` y se reutilizan.

### Correr con otro método de máscara

Los cuatro scripts aceptan el método como argumento:

```powershell
python ejecutar_pipeline.py sam2
python 07_metricas_completas.py sam2
python 06_estadisticas_avanzadas.py sam2
python 08_figuras_metricas.py sam2
```

Métodos válidos: `espectral`, `exg`, `sam2`. Cada uno escribe en su propia
carpeta (`salidas/<metodo>/`), así que **correr uno nunca pisa los
resultados de otro**.

Para cambiar cuál es el default: una línea en `pipeline/rutas.py`,
`METODO_POR_DEFECTO`.

---

## 2. Dónde queda cada resultado

Todo bajo `pipeline/salidas/<metodo>/`:

```
tablas/indices_maestro.csv        una fila por toma: mediana e IQR de cada
                                  índice, n de píxeles, % de RE saturada
tablas/metricas_completas.csv     24 tomas × 8 índices × ~25 estadísticos
tablas/correlacion_pixel.csv      matriz R² entre índices, nivel píxel
tablas/correlacion_toma.csv       matriz R² entre índices, nivel toma
tablas/incidencia_severidad.csv   incidencia / severidad / afectación
tablas/estadisticas_distribucion.csv   distribución por toma (GNDVI/NDVI/CI_RE)
tablas/metricas_referencia.csv    d de Cohen y Wasserstein contra controles

figuras/serie_GNDVI.png           evolución por planta a lo largo de las visitas
figuras/heatmap_GNDVI.png         planta × visita, anotado
figuras/boxplot_GNDVI.png         dispersión dentro de cada toma
figuras/est_varianza_por_indice.png   dónde vive la variación
figuras/est_potencia.png          cuántas réplicas harían falta
figuras/est_efecto_planta.png     diferencias entre plantas sin iluminación
figuras/met_correlacion.png       matrices R² entre índices
figuras/met_familias_indices.png  los 8 índices agrupados por lo que miden
figuras/met_moran.png             agrupamiento espacial

mapas/                            72 PNG de QA: un mapa por toma e índice
pixeles/                          72 arrays con todos los píxeles válidos
```

Se abren directamente desde el explorador de archivos de VS Code. Son PNG y
CSV normales.

---

## 3. Comparar métodos de segmentación

Esto es análisis aparte, no hace falta para el pipeline de índices:

```powershell
python 12_evaluacion_mascaras.py    # genera y mide las 4 máscaras de las 24 tomas
python 13_figuras_mascaras.py       # figuras de esa comparación
python 14_exg_vs_sam2.py            # ExG vs SAM2 aislados, con contorno
```

Resultados en `salidas/segmentacion/`. `12` necesita GPU (corre SAM2).

---

## 4. Agregar datos nuevos (una misión más)

1. Copiar las capturas de la tarjeta SD a `datos_crudos/MisionN_.../`.
2. Crear las carpetas de destino y copiar a mano las 4 bandas + el JPG de
   cada planta:
   ```
   datos/planta_01/visita_AAAA-MM-DD/
       DJI_..._MS_G.TIF   _MS_R.TIF   _MS_RE.TIF   _MS_NIR.TIF   ..._D.JPG
   ```
   Esto se hace mirando el JPG `_D` de cada toma para saber qué planta es
   (hay piedras numeradas en las esquinas del encuadre). No hay script que
   lo automatice: con 8 plantas es más rápido y más confiable a mano.
3. Agregar la fecha nueva a la lista `VISITAS` en los scripts que la tienen
   fija: `06`, `07`, `12`, `14`.
4. Correr los cuatro comandos del punto 1.

---

## 5. Si algo falla

| síntoma | causa probable | qué hacer |
|---|---|---|
| `FileNotFoundError` con una ruta que incluye `datos` | la terminal no está en `pipeline/`, o alguien usó una ruta relativa | usar `rutas.DATOS`; nunca `"datos/..."` |
| `torch.cuda.is_available()` da `False` | build de PyTorch sin kernels para Blackwell | reinstalar con el índice cu128 |
| `ModuleNotFoundError: sam2` | falta el paquete | `pip install sam2` — solo hace falta para el método `sam2` |
| SAM2 tarda muchísimo la primera vez | está cargando 324 MB de pesos | normal; después se cachea en memoria del proceso |
| una toma falla y el lote sigue | `procesar_lote()` captura el error por toma | leer el mensaje: suele ser una banda faltante en esa carpeta |
| los números cambiaron y no debían | se corrió con otro `metodo_mascara` | revisar en qué carpeta quedó la salida |
| `exiftool` no encontrado | ruta hardcodeada distinta | ajustar `EXIFTOOL_PATH` en `01_preprocesamiento.py` |

**Los cubos son caché seguro.** Si se sospecha que un cubo quedó corrupto,
borrar el `.npy` de esa toma en `salidas/cubos/` y volver a correr: se
reconstruye solo. Borrarlos todos obliga a rehacer el co-registro de las 24
tomas (~15-20 min), pero no pierde nada irrecuperable.

---

## 6. Qué NO hacer

- **No editar `entregables/historial/`** — es el borrador v1, conservado a
  propósito como historial.
- **No versionar `modelos/`** (508 MB) ni `salidas/cubos/` (3,5 GB).
- **No comparar resultados entre métodos de máscara distintos** sin decirlo
  explícitamente. `salidas/espectral/` y `salidas/exg/` contienen números
  calculados sobre máscaras diferentes; mezclarlos en una misma tabla sin
  aclararlo lleva a conclusiones falsas.
- **No usar `sam2` para calcular índices foliares** sin leer antes
  `salidas/segmentacion/tablas/evaluacion_mascaras.csv`: SAM2 rellena los
  huecos entre hojas con maceta, tierra y sombra (3,8 % de fondo
  incorporado). Sirve para área de dosel o crecimiento, no para promediar
  índices de hoja.
