# Proyecto: índice de vegetación relativo (CI_RE) en cacao — LUAS-EPN

## Objetivo de esta carpeta

Calcular un índice de vegetación (CI_RE, índice de clorofila del borde
rojo) a partir de fotos multiespectrales proximales de 8 plantas de
cacao, tomadas en 4 visitas de campo, para comparar entre plantas y en
el tiempo. Es una comparación **preliminar para mostrarle a la
directora del proyecto** — no es para un paper todavía.

Mientras el análisis estuvo abierto, la regla fue no generar ningún
documento de reporte o presentación, solo datos procesados (CSV) y
figuras comparativas (PNG). Esa fase terminó el 2026-08-13: con las 24
tomas procesadas y el análisis de coherencia fisiológica cerrado (ver
"Conclusión final de esta comparación preliminar" más abajo), sí se
generó una presentación — `presentacion_directora.html`, raíz del
workspace — para PhD. Jenny Ruales e Ing. Carolina Ramos. A pedido
explícito, no es un resumen ejecutivo corto: es un informe técnico de
12 secciones (teoría de índices y su relación con clorofila, espectro
electromagnético y bandas del sensor, metodología de campo, metadatos,
irradiancia/panel, pipeline píxel→máscara, problemas resueltos,
resultados completos por índice, mapas por planta, discusión,
conclusiones y recomendaciones) que expone el método antes de llegar
al veredicto — no lo abre con la conclusión. Es la única excepción a
la regla, motivada por haber
llegado a un cierre, no por abandonarla: si el análisis se reabre con
datos nuevos (más visitas, panel de calibración), la regla de "solo
CSV y PNG, sin reporte" vuelve a regir hasta el siguiente cierre.

No hay conversión a microgramos de clorofila por cm² — se decidió
reportar el índice como **relativo** (ver sección de decisiones).

## Contexto del proyecto más amplio (por si es relevante)

Investigación de detección de cadmio en cultivos de cacao vía
teledetección UAV multiespectral, en el marco de LUAS-EPN (proyecto
PIM-24-01, grupo ATA-RG, Escuela Politécnica Nacional, Ecuador),
dirigido por la PhD. Jenny Ruales, con la Ing. Carolina Ramos también
involucrada en el proyecto (destinataria conjunta, con Jenny Ruales, de
`presentacion_directora.html`). La cadena lógica completa del
proyecto es Cd en suelo → Cd en tejido → baja clorofila → cambia la
reflectancia — pero esta carpeta específica solo cubre el primer paso
óptico (reflectancia → índice de vegetación), sin llegar a clorofila
en unidades físicas ni a cadmio.

**Diseño experimental de las 8 plantas** (dato de campo, confirmado
2026-08-14, no está en ningún archivo de `datos/`): dos variedades de
cacao bebé — `planta_01`-`planta_05` son tipo **Nacional**,
`planta_06`-`planta_08` son tipo **CCN51**. `planta_01` y `planta_06`
son controles SIN cadmio agregado (uno por variedad). Las otras 6
recibieron cadmio insertado en tierra-raíz en las siguientes dosis:

| Planta | Variedad | Dosis Cd (µg/L) |
|---|---|---|
| planta_01 | Nacional | 0 (control) |
| planta_02 | Nacional | 0.5 |
| planta_03 | Nacional | 1.0 |
| planta_04 | Nacional | 1.5 |
| planta_05 | Nacional | 3.0 |
| planta_06 | CCN51 | 0 (control) |
| planta_07 | CCN51 | 1.5 |
| planta_08 | CCN51 | 3.0 |

El grupo Nacional cubre un gradiente completo de 5 dosis; CCN51 solo
tiene 3 puntos. Con este mapeo real ya se pudo calcular la correlación
dosis-GNDVI dentro de Nacional: **r=-0.20** (débil, dirección esperada,
pero no distinguible de ruido con n=5 — el GNDVI más alto de las 8
plantas, `planta_02`=0.535, corresponde a la segunda dosis MÁS BAJA,
0.5 µg/L, no a la dosis cero). En CCN51 el patrón es aún más plano
(0.467→0.474→0.473 para 0/1.5/3 µg/L). La VARIEDAD separa más que la
dosis: Nacional promedia GNDVI=0.509, CCN51 promedia 0.471 (brecha de
0.037, mayor que cualquier efecto de dosis intra-variedad) — ver
"Conclusión final de esta comparación preliminar" y
`presentacion_ExperimentoArchidona_v2.html` para el desarrollo completo.

---

## Hardware y condiciones de captura

- **Cámara**: DJI Mavic 3M (M3M). Bandas monobanda: G (550±16 nm), R
  (650±16 nm), RE (730±16 nm), NIR (860±26 nm), TIFF de 16 bits,
  2592×1944 px. Más una cámara RGB aparte que da JPG.
- **IMPORTANTE**: la banda RE de este sensor está en 730 nm, no en
  705-717 nm como MicaSense y la mayoría de la literatura. Ninguna
  curva de calibración publicada es transferible a este sensor sin
  reajustar coeficientes propios.
- **Montaje**: NO es vuelo de dron. El equipo se monta fijo en el
  tope de una escalera y se fotografía cada planta en maceta desde
  arriba, ortogonal, a corta distancia (~2-3 m). A esa distancia el
  paralaje físico entre las 4 cámaras del M3M (separadas unos 3 cm)
  produce un desplazamiento real de ~20-25 px entre bandas — por eso
  el co-registro (ECC + homografía) es imprescindible, cosa que a
  altura de vuelo normal sería despreciable.
- **Sin panel de calibración radiométrica** en ninguna de las 4
  visitas. Se usa reflectancia RELATIVA (pseudo-reflectancia),
  corrigiendo por ganancia, tiempo de exposición e irradiancia leídos
  de los metadatos XMP de cada banda (ver sección de pipeline).
- **Fondo**: las plantas están sobre una superficie con textura
  visible (se sospecha lona/plástico azul, no confirmado del todo)
  bajo una estructura con techo mixto (partes metálicas opacas +
  paneles translúcidos). El techo hace que el sensor de luz solar
  integrado del M3M (que asume vista despejada del cielo) sea poco
  fiable en términos absolutos, aunque su uso relativo entre tomas de
  la misma sesión se considera razonable. **Confirmado visualmente**
  (fotos RGB de `planta_06` y `planta_08`, revisadas durante el
  diagnóstico): es lona plástica azul brillante, no una superficie de
  concreto/piso — coincide con la sospecha original.
- **Identificación de tomas en campo**: piedras numeradas colocadas en
  las esquinas del encuadre, visibles en las fotos RGB, usadas para
  saber a mano qué captura corresponde a qué planta.
- **4 visitas**:
  - Misión 1: 2026-07-06, ~12:36 hora local. Ganancia baja (~3.05-3.55),
    irradiancia alta (~584-724, unidades internas del sensor), ISO
    nativo bajo (~360), Light Value EXIF alto (~9.1) — las 4 señales de
    cámara de acuerdo en que fue la sesión con MÁS luz llegando al
    sensor. **Pero según recuerda Victor, fue el día más nublado de
    los tres, incluso con algo de lluvia** — lo opuesto a lo que
    sugeriría "más luz" a primera vista. Con montaje sin panel y techo
    de luz solo lateral, esto SÍ es físicamente consistente: un cielo
    nublado brillante y uniforme entrega más luz difusa a una zona
    sombreada de lo que entrega un cielo despejado, porque en un día
    despejado casi toda la energía viaja en el haz solar directo (que
    el techo bloquea) y a la zona bajo techo solo le llega el
    componente difuso del cielo azul, más tenue en comparación — el
    mismo motivo por el que un pórtico se ve más iluminado en un día
    nublado que a la sombra en un día soleado. Consistente además con
    que la irradiancia de esta misión fue muy estable entre las 8
    plantas (~8% de variación, ver abajo) — una capa de nubes uniforme
    da luz estable; sol intermitente no.
  - Misión 2: 2026-07-14, ~11:29. Ganancia ~8.58, irradiancia ~201,
    ISO ~860, Light Value ~7.9 — sesión de luz intermedia.
  - Misión 3: 2026-07-20, ~11:04. Ganancia ~11.4, irradiancia ~158,
    ISO ~1140, Light Value ~7.5 — la sesión con MENOS luz de las tres.
  - Misión 4: carpeta `Mision4_040822026`, fecha real confirmada por
    metadatos: 2026-08-04. **NO se procesa en esta comparación.** Ese
    día se hizo el monitoreo estático en la escalera pero solo se
    guardaron en la SD las fotos RGB, no las 4 bandas multiespectrales
    — no hay forma de calcular CI_RE para esas 8 plantas. Las 7 tomas
    multiespectrales que sí existen en esa carpeta (con archivos
    `_PPKNAV/_PPKOBS/_PPKRAW`, típico de vuelo real con GPS PPK) son de
    un vuelo de dron aparte para monitorear 3 árboles de cacao adultos
    en campo — pertenece a la siguiente etapa del estudio, no a esta
    comparación de 8 plantas en maceta. Esta carpeta preliminar cubre
    entonces **3 visitas** (24 tomas: 8 plantas × 3 misiones), no 4.
- **Confirmado con metadatos reales** (no supuesto): la iluminación
  varía muchísimo ENTRE visitas (hasta ~4×, corroborado de forma
  independiente por el sensor de irradiancia, el ISO/ganancia de
  autoexposición de la cámara, y el Light Value EXIF — los tres de
  acuerdo) pero es estable DENTRO de una misma visita (~8% de
  coeficiente de variación entre las 8 plantas de la Misión 1).
- **IMPORTANTE — "más luz de sensor" ≠ "día más soleado"** bajo este
  montaje con techo y luz solo lateral (ver Misión 1 arriba). No asumas
  que la sesión con menor ganancia fue la más soleada; puede ser al
  revés. Esto tiene una consecuencia real para interpretar tendencias
  temporales de GNDVI/CI_RE — ver "Verificación de coherencia
  fisiológica" más abajo.

---

## Decisiones metodológicas ya tomadas (no las reabras sin preguntar)

1. **Sin calibración a clorofila absoluta.** No se van a conseguir
   datos de laboratorio (extracción Lichtenthaler) a tiempo. Se
   reportan los índices como relativos — **GNDVI como principal, CI_RE
   como apoyo** (ver "Problema A, segunda vuelta" más abajo: CI_RE
   resultó demasiado sensible a la saturación de RE en este dataset).
   Un eventual script de regresión empírica contra laboratorio (`03_...`)
   o inversión PROSPECT-D (`04_...`) nunca se llegó a escribir — no
   existen todavía, quedan como opción futura si cambia esta decisión.
2. **Modo de reflectancia**: `modo="sin_panel"` en
   `procesar_toma()`, siempre. El modo `"panel"` existe en el código
   pero nunca se usa (nunca hubo panel en campo).
3. **Nivel de negro confirmado**: 3200 (constante, verificado en
   metadatos reales de varias tomas) — no el 4096 genérico que se
   había asumido al inicio.
4. **exiftool**: la ruta está hardcodeada en
   `EXIFTOOL_PATH` dentro de `01_preprocesamiento.py`
   (`C:\Users\vic_a\exiftool\exiftool.exe`) para no depender del PATH
   del sistema, que dio problemas repetidos.
5. **SAM / segmentación por IA**: evaluado y descartado por ahora.
   Requeriría registrar la cámara RGB (que es un sensor físico
   distinto, con su propio centro óptico) contra las bandas
   multiespectrales — complejidad no justificada para el problema
   actual. Queda como opción futura si los arreglos más baratos no
   alcanzan.

---

## Estructura de carpetas

**Reorganizada el 2026-09-07 (octava ronda). El mapa vivo esta en
`README.md`, en la raiz** -- ahi estan la estructura completa, la tabla de
que hace cada script y como se corre todo. Aqui solo lo esencial:

```
Chlorophyll_Image_Analysis/
  README.md            <- PUNTO DE ENTRADA: mapa del framework
  CLAUDE.md            <- este archivo: decisiones e historial
  datos/               <- ENTRADA: planta_XX/visita_YYYY-MM-DD/
  datos_crudos/        <- copias de la tarjeta SD (Mision1..4), agrupadas
  modelos/             <- checkpoints de SAM2 (508 MB, no versionar)
  entregables/         <- informes html/pdf finales
    historial/         <- borradores conservados, no editar
  pipeline/
    rutas.py           <- UNICA fuente de rutas del framework
    ejecutar_pipeline.py
    01..14_*.py
    salidas/
      cubos/           <- 24 cubos, COMPARTIDOS entre metodos
      espectral/ exg/ sam2/    <- un juego identico por metodo:
                                  pixeles/ mapas/ tablas/ figuras/
      segmentacion/    <- comparacion ENTRE metodos
      diagnostico/
```

**El cambio de fondo respecto a la estructura anterior**: el metodo de
mascara paso de ser un SUFIJO en el nombre del archivo
(`indices_maestro_exg.csv`) a ser una CARPETA
(`salidas/exg/tablas/indices_maestro.csv`). Con tres metodos, el esquema de
sufijos dejaba 432 archivos sueltos en una sola carpeta y obligaba a repetir
la logica del sufijo en seis scripts. Ahora esa logica vive una sola vez, en
`rutas.py`.

**Trampa de rutas que ya causo varios errores**: la terminal de VS Code
normalmente esta parada en `pipeline\`, pero `datos\` es su carpeta
**hermana**, no una subcarpeta. Usar `rutas.DATOS`, nunca una ruta relativa
`"datos\..."`.


**Nota sobre "Ruta A/B"**: la decision metodologica de arriba (sin
calibracion a clorofila absoluta) se tomo ANTES de escribir ningun
codigo de calibracion — `03_ruta_a_calibracion.py` y
`04_ruta_b_prospect.py` nunca llegaron a crearse. Si en el futuro se
consigue calibrar contra clorofila de laboratorio, hay una base para
esa ruta: `agregar_roi()` y `marcar_rois()` en `02_mascara_e_indices.py`
(marcar ROIs de hojas muestreadas a mano y resumir su indice) ya existen
y no se usan en el pipeline activo — quedaron ahi por si hace falta esa
comparacion mas adelante.

---

## El pipeline, script por script

### `01_preprocesamiento.py` — sensor crudo → cubo de pseudo-reflectancia
- Lee metadatos XMP por banda vía exiftool: `leer_irradiancia()`,
  `leer_parametros_camara()` (SensorGain, ExposureTime).
- `corregir_plano()`: resta nivel de negro (3200), aplica flat field
  si existe (no hay fotos de referencia capturadas, así que en la
  práctica siempre se corre con `flat_fields=None` — vineteo sin
  corregir, aceptable para esta comparación preliminar).
- **Deteccion de saturación** (agregado recientemente): cualquier
  píxel con DN crudo ≥ `UMBRAL_SATURACION` (60000 de 65535 máx) se
  marca `NaN` ANTES de cualquier otra corrección. No es opcional —
  ver Problema B más abajo, esto está resolviendo algo real pero con
  una consecuencia severa que falta terminar de diagnosticar.
- `alinear_a_referencia()`: co-registro banda→NIR por ECC +
  homografía. Acepta un parámetro `roi` para restringir el CÁLCULO
  de la transformación a una región central (por defecto, 60%
  central de la imagen) — esto evita que el fondo, que tiene más
  textura que las hojas y está a otra profundidad, domine el ajuste
  a costa de la precisión sobre la planta. La composición de
  coordenadas (`T @ warp_local @ T_inv`) fue verificada con pruebas
  sintéticas y es correcta.
- `dn_a_pseudo_reflectancia()`: normaliza por
  `SensorGain × ExposureTime`, luego por `Irradiance` — ambos leídos
  del TIFF de cada banda. Esto es lo que da la reflectancia RELATIVA
  que se usa en todo el proyecto (no hay reflectancia absoluta sin
  panel).
- `procesar_toma()`: orquesta todo lo anterior para una toma
  completa (4 bandas). Imprime, por banda: correlación ECC (con
  aviso si <0.5), ganancia/exposición/irradiancia leídas, y avisos de
  saturación.

### `02_mascara_e_indices.py` — índices y máscara de hoja válida
- `calcular_indices()`: CI_RE, CI_green, NDRE, GNDVI, NDVI, CVI,
  RE_R, MSR_RE. (No hay MCARI ni TCARI/OSAVI — el M3M no tiene banda
  cerca de 700 nm).
- `mascara_hoja()`: encadena cuatro filtros — (1) vegetación por
  **triple criterio Otsu, NDVI Y GNDVI Y CI_RE simultáneamente** (NDVI+
  GNDVI solos no bastan porque el fondo de este dataset da valores
  prácticamente iguales a los de hoja sana — ver Problema A); (2)
  descarte de sombra propia por percentil de NIR; (3) descarte de
  reflejo especular por percentil de brillo total; (4) apertura extra
  (`erosion_extra`, corta islas de fondo unidas a la planta por un hilo
  delgado de píxeles) + filtro de tamaño de blob (absoluto Y relativo al
  blob más grande, `area_min_px`/`area_prop_min`, por defecto 12%) para
  descartar islas de fondo desconectadas — ver "Problema A, segunda y
  tercera vuelta" más abajo, con la limitación conocida de que también
  descarta algo de hoja real desconectada (cuantificado ahí).
- `diagnostico_reflectancia_roi()`: imprime reflectancia e índices
  dentro de una ROI marcada a mano, tolerante a NaN (reporta % de
  píxeles saturados/NaN por banda e índice). Ya se corrió extensamente
  sobre datos reales (ver "problemas abiertos" más abajo) — fue la
  herramienta clave para encontrar que NDVI/GNDVI no separan el fondo de
  la hoja.

### `05_lote_indices.py` — orquestador de lote
- `listar_tomas()`: descubre automáticamente las 24 carpetas
  `planta_XX/visita_.../` y su prefijo de archivo compartido.
- `procesar_una_toma()` / `procesar_lote()`: corren el pipeline
  completo sobre todas las tomas, arman `salidas/indices_maestro.csv`
  (mediana + IQR de cada índice por toma, más `pct_RE_saturado_en_mascara`
  y el flag `CI_RE_confiable` — ver Problema B), guardan por toma el
  cubo completo (`_cubo.npy`), los píxeles válidos de CI_RE, GNDVI y
  NDVI (`_CI_RE_px.npy`, `_GNDVI_px.npy`, `_NDVI_px.npy`, para los
  boxplots) y un mapa falso color de QA por índice (`_CI_RE.png`,
  `_GNDVI.png`, `_NDVI.png`).
- Tres gráficas comparativas por índice — `graficar_series_temporales()`,
  `graficar_heatmap()` (planta × visita, anotado), y
  `graficar_boxplot_distribucion()` (ahora reciben `indice=...`,
  default `GNDVI`/`GNDVI_mediana` porque es el índice principal) — la
  última muestra dispersión DENTRO de cada foto; está documentado
  explícitamente que no debe usarse para significancia estadística
  entre plantas (eso requeriría las medianas por toma como unidad de
  análisis, no los píxeles individuales — pseudo-réplica si no).
- `guardar_overlay_alineacion()`: diagnóstico visual de co-registro
  (superpone dos bandas en rojo/cian; bordes con "fleco" de color =
  desalineamiento real).

### `ejecutar_pipeline.py`
El punto de entrada real. Configura `CARPETA_DATOS` (ruta absoluta) y
`CARPETA_FLAT_FIELDS` (`None`, no hay fotos de referencia), corre
`procesar_lote()` y genera las nueve figuras comparativas (serie +
heatmap + boxplot, para GNDVI, CI_RE y NDVI cada uno — GNDVI primero,
es el índice principal). Esto es lo que Victor ejecuta con el botón Run
de VS Code.

### `06_estadisticas_avanzadas.py` — estadística más allá de la mediana

Creado el 2026-08-27, a pedido de Victor ("la mediana quizá no nos está
mostrando nada"). NO es parte de `ejecutar_pipeline.py` — se corre aparte y
consume los `_px.npy` ya generados (28.8 millones de píxeles entre los 3
índices), no el CSV resumido.

- `tabla_distribucion()`: ~18 estadísticos por toma (media, SD, p05→p95,
  IQR, asimetría, curtosis, MAD, CV) → `salidas/estadisticas_distribucion.csv`
  (72 filas = 24 tomas × 3 índices).
- `descomponer_varianza()`: reparte la varianza de las 24 medianas en
  misión / planta / residual. Diseño cruzado 8×3 SIN replicación, así que
  la interacción planta×misión no se separa del error — van juntas como
  residual.
- `efecto_minimo_detectable()`: traduce el SD residual a "qué diferencia
  detectaría un t-test con n plantas por grupo, 80% de potencia".
- Seis figuras `est_*.png` (ver hallazgos abajo).

**Nota de paleta**: los acentos del informe (moss `#3B6B49`, slate `#3E5972`,
rust `#B1502B`) se verificaron con los checks del validador de paletas y NO
sirven como paleta de datos categórica — moss vs. slate da ΔE=10.1 en visión
normal (piso 15) y moss vs. rust colapsa a 3.8 bajo protanopia (piso 6).
Funcionan como acentos de texto, donde nunca son categorías adyacentes. Las
figuras usan azul `#2a78d6` / naranja `#eb6834` (validadas) y gris para
"residual", que no es una categoría sino lo no explicado.

### `test_saturacion.py` y `test_diagnostico_completo.py`
Scripts de diagnóstico puntual sobre una sola toma (no parte del
pipeline de producción). El segundo es el más completo: saturación por
banda + comparación plástico-vs-hoja + preview con cuadrícula de
píxeles (para leer ROIs a ojo, ya que no hay forma de usar la ventana
interactiva de `cv2.selectROI` en este flujo) + mapa de la máscara
resultante. Ya se corrió sobre Misión 1 y Misión 3 (ver sección de
problemas abiertos) y llevó al arreglo del Problema A.

---

## LOS DOS PROBLEMAS ABIERTOS — diagnosticados y con arreglo aplicado

Ambos se investigaron con `test_diagnostico_completo.py` (ahora existe,
antes solo estaba descrito) sobre `planta_01/visita_2026-07-06`
(Misión 1, soleada) y `planta_01/visita_2026-07-20` (Misión 3,
nublada). Los números reales quedan documentados aquí porque explican
*por qué* el arreglo es como es — no los reabras sin volver a mirar
estos datos.

### Problema A — el fondo se colaba en la máscara de vegetación — RESUELTO (validar en el lote completo)

**Causa confirmada con números reales**, no solo hipótesis: NDVI y
GNDVI del fondo (plástico/lona) resultaron PRÁCTICAMENTE IGUALES a los
de hoja sana en las dos tomas revisadas:
- Misión 1: NDVI fondo=0.697 vs hoja=0.715; GNDVI fondo=0.530 vs
  hoja=0.526.
- Misión 3: NDVI fondo=0.620 vs hoja=0.651; GNDVI fondo=0.481 vs
  hoja=0.493.

No era un problema de umbral — subir `gndvi_min` no lo hubiera
arreglado, las dos poblaciones se superponen en ambos índices.

**Lo que sí separó**: `CI_RE = NIR/RE - 1`. Misión 1: fondo=4.38 vs
hoja=0.26 (17× de diferencia, separación fuerte). Misión 3: fondo=4.19
vs hoja=3.39 (separación más débil, probablemente porque el fondo
tiene reflectancia absoluta muy baja — cerca del piso de ruido del
sensor, ~0.0003-0.002 — y ahí los índices tipo razón se vuelven
ruidosos).

**Arreglo aplicado**: `mascara_hoja()` en `02_mascara_e_indices.py`
ahora exige un TERCER criterio — `CI_RE < ci_re_max` (umbral Otsu
automático por toma, igual que NDVI/GNDVI) — además de NDVI y GNDVI.
Los píxeles con RE saturada (NaN) NO se excluyen por este criterio
específico (para no agravar el Problema B). Validado visualmente
(`*_mascara.png` en `salidas_diagnostico/`) en las dos tomas: el
fondo desaparece casi por completo y la máscara sigue el contorno real
de las hojas. Cobertura de máscara bajó de 59.6%→19.0% (Misión 1) y de
72.3%→14.9% (Misión 3), coherente con lo que ocupa la planta en el
encuadre. **Pendiente**: revisar visualmente los `*_CI_RE.png` del
lote completo (32→24 tomas) para confirmar que no se está comiendo
hoja real en otras misiones/plantas — la validación fue con solo 2
tomas.

### Problema B — la exclusión por saturación — estructural, no es un bug de la cadena

**Confirmado con `test_diagnostico_completo.py`**: RE satura 8.0% del
encuadre completo en Misión 1 (soleada) y 12.0% en Misión 3 (nublada)
— pero dentro del ROI central donde está la planta, sube a 20.5% y
31.2% respectivamente. Los otros tres bandas (G, R, NIR) están limpias
(<0.02%).

**Causa raíz encontrada**: cada banda auto-expone de forma
INDEPENDIENTE, y RE consistentemente recibe la ganancia más alta de
las 4 en ambas misiones (11.75 y 23.5, vs. 3.55 y 11.4 de NIR). No es
que el día esté más o menos nublado — RE está estructuralmente más
expuesta que las demás bandas en este sensor/configuración, por eso
satura tanto incluso en la misión soleada.

**Pregunta respondida — ¿el warp infla el NaN?**: se midió
directamente (comparando NaN pre-warp vs. post-warp del mismo archivo
RE de Misión 3): 12.05% → 13.82%, un crecimiento relativo de ~14.6%.
Real pero NO es la causa dominante — la gran mayoría del NaN (~87%) ya
estaba en el DN crudo antes de cualquier corrección.

**Conclusión**: es un límite estructural real de los datos (hojas de
cacao muy reflectivas en 730 nm, a corta distancia, con la banda RE
sobre-expuesta por el propio auto-exposure de la cámara), no un bug de
la cadena de corrección. `UMBRAL_SATURACION=60000` parece razonable
(percentil 99.9 de las bandas saturadas cae justo en el techo del
sensor, ~65520 — no está cortando de más). Se acepta la pérdida de
datos como límite real; queda documentada aquí para la directora del
proyecto en vez de intentar "arreglarla" con más código.

### Hallazgo adicional, no estaba en la lista original

La correlación ECC del co-registro salió floja para G y R en ambas
tomas revisadas (0.34–0.43, por debajo del umbral 0.5 que el propio
`01_preprocesamiento.py` marca como aviso), visible como flecos de
color en los bordes de la imagen. Puede estar mezclando algo de fondo/
hoja en los bordes y afectar tanto al Problema A como al B. No se
investigó a fondo todavía — si el heatmap/boxplot del lote completo
salen raros, revisar esto primero con `guardar_overlay_alineacion()`.

### Problema A, segunda vuelta — filtro de tamaño de blob (RESUELTO) + CI_RE se descarta como métrica principal

Al correr el lote completo de 24 tomas, `planta_06` y `planta_08` se
dispararon en CI_RE en las visitas 2 y 3 (hasta 10x lo normal, vs. ~4x
del resto) mientras el resto de plantas subía de forma pareja. Se
investigó con `test_diagnostico_completo.py`, agregando un análisis de
componentes conectados (`cv2.connectedComponentsWithStats`) sobre la
máscara de cada toma sospechosa:

- **Causa real, confirmada con coordenadas exactas**: además del blob
  principal (la planta), quedaban islas pequeñas y desconectadas de
  fondo (recortadas y verificadas visualmente — plástico vacío, sin
  hoja) que SÍ pasaban el criterio NDVI+GNDVI+CI_RE. Perfil espectral
  de esas islas: NDVI~0.45-0.51, GNDVI~0.33-0.42 (mucho más bajo que la
  hoja real, ~0.70-0.76, pero igual arriba del umbral Otsu de esa toma)
  y CI_RE~2.2-2.6 (más alto que el blob principal). Como el fondo casi
  nunca satura en RE (su reflectancia absoluta es demasiado baja para
  llegar al techo del sensor) mientras que gran parte de la hoja real sí
  satura, estas islas de fondo terminan sobre-representadas en la
  mediana de CI_RE — el efecto es peor cuanto más satura la toma.

- **Arreglo aplicado**: `mascara_hoja()` ahora exige, además de los tres
  criterios espectrales, que cada blob conectado tenga un área mínima
  de `max(area_min_px, area_prop_min * area_del_blob_mas_grande)`
  (`area_prop_min=0.15` por defecto). La planta forma un blob contiguo
  dominante; las islas de fondo son mucho más chicas y quedan afuera.
  Validado en `planta_06`, `planta_08` (islas de fondo desaparecen por
  completo, solo sobrevive el blob de la planta) y en `planta_01`,
  `planta_03` (sin cambio significativo — un blob secundario grande en
  `planta_01`, que sí parece hoja real por su NDVI/GNDVI, se conserva
  porque supera el 15%).

- **Resultado tras re-correr el lote**: el salto de la Misión 2
  (2026-07-14) para `planta_06`/`planta_08` casi desapareció (1.54→0.48
  y 1.68→0.60) — era, en su mayoría, exactamente este problema. PERO la
  Misión 3 (2026-07-20) se mantuvo elevada (1.95 y 2.28) incluso
  usando SOLO el blob dominante de la planta (confirmado con
  componentes conectados: ya no hay ninguna isla de fondo mezclada).

- **Diagnóstico final**: se regeneraron `serie_GNDVI.png` y
  `heatmap_GNDVI.png` a partir del mismo `indices_maestro.csv` (sin
  reprocesar nada — GNDVI_mediana ya estaba calculado). Bajo GNDVI,
  `planta_06` y `planta_08` NO muestran ninguna anomalía: se mantienen
  en el rango bajo-normal del grupo (0.44-0.49) las 3 visitas, sin
  ningún salto. Como GNDVI no usa la banda RE (comprometida por
  saturación, ver Problema B), esto es evidencia fuerte de que el
  CI_RE elevado de esas 2 plantas en Misión 3 es un ARTEFACTO del sesgo
  de selección que introduce la saturación de RE (los pocos píxeles de
  hoja que sobreviven sin saturar no son una muestra representativa),
  no una diferencia real de clorofila.

- **Decisión adoptada para el entregable**: reportar **GNDVI como
  índice principal de comparación**, con CI_RE como apoyo/contexto (no
  al revés). No es que CI_RE esté mal calculado — es que, bajo el nivel
  de saturación de RE que tiene este dataset, es demasiado sensible al
  sesgo de qué píxeles sobreviven. GNDVI y NDVI tienen el problema
  inverso (no distinguen el plástico de fondo — por eso siguen sin ser
  suficientes para la MÁSCARA, ver Problema A arriba), pero una vez que
  la máscara ya aisló píxeles de hoja real, son mucho más estables como
  indicador para REPORTAR. Ambos roles conviven: CI_RE ayuda a construir
  la máscara, GNDVI protagoniza la comparación final.

- **Pendiente, no bloqueante**: un recorte manual grueso (bounding box
  aproximado por planta) antes de la máscara espectral sería una capa
  adicional barata para descartar el fondo lejano del encuadre desde el
  principio. No se implementó todavía — necesita revisar el encuadre de
  las 8 plantas a ojo primero. El filtro de tamaño de blob ya resuelve
  el caso concreto que se encontró.

### Problema A, tercera vuelta — hilo delgado de fondo unido al blob principal (RESUELTO)

En `planta_01_2026-07-14`, el mapa `CI_RE.png` mostraba una línea roja
horizontal completa cruzando la parte superior del encuadre, separada
visualmente de la planta. `connectedComponentsWithStats()` la reportaba
como PARTE del mismo blob de 793,189 px que la planta real — el filtro
de área proporcional (segunda vuelta, arriba) no la detecta porque un
hilo delgado de píxeles (una cadena de islas de fondo moteadas) la unía
al blob principal, así que cuenta como un solo blob grande.

**Se probó reconstrucción morfológica primero (no funcionó)**: erosionar
fuerte una copia y reconstruir por dilatación geodésica dentro de la
máscara original NO sirve para esto — si el hilo sigue presente en la
máscara base, la reconstrucción lo vuelve a rellenar por completo en
cuanto toca una semilla, sin importar qué tan delgado sea (confirmado
con un caso sintético). Solo elimina componentes que no tocan NINGUNA
semilla — no separa dos blobs grandes unidos por un cuello delgado.

**Lo que sí funciona**: una APERTURA extra (erosionar N veces y volver a
dilatar N veces con el mismo kernel) antes de buscar componentes
conectados. El hilo desaparece en la erosión y, a diferencia de la
reconstrucción, la dilatación posterior no lo recupera. `erosion_extra=2`
(nuevo parámetro de `mascara_hoja()`, encima de la erosión de retranqueo
que ya existía) corta el hilo por completo — validado visualmente
(`planta_01_2026-07-14_CI_RE.png` ya no tiene la línea) — con un
encogimiento mínimo del borde real de hoja (~0.4% de área en pruebas
sintéticas y en esta misma toma).

### Columna nueva en el CSV: `pct_RE_saturado_en_mascara` + `CI_RE_confiable`

`procesar_una_toma()` ahora calcula, dentro de la máscara FINAL de cada
toma (no del encuadre completo), qué porcentaje de píxeles tiene RE
saturada (NaN). Se agrega `CI_RE_confiable = pct_RE_saturado_en_mascara
<= 20`.

**Resultado, y es contundente**: de las 24 tomas, **23 salen
`CI_RE_confiable = False`** — la mayoría con 60-98% de saturación DENTRO
de la máscara (no del encuadre). Solo `planta_05_2026-07-06` pasa
(13.6%). Esto tiene una explicación física clara: la máscara ya
selecciona deliberadamente los píxeles MÁS brillantes/mejor iluminados
de la hoja (el filtro de sombra descarta el percentil inferior de NIR) —
y esos son justo los píxeles con más probabilidad de saturar en RE
(la banda con la ganancia más alta de las 4). O sea, la mediana de CI_RE
en casi todas las tomas se calcula sobre una muestra chica y sesgada
(el 2-35% de píxeles que no saturó), no sobre la hoja en general.
Confirma con un número exacto por toma lo que antes solo se sabía en 2
tomas puntuales (Misión 1 y Misión 3 de `planta_01`).

Efecto colateral al volver a correr el lote con `erosion_extra=2`: el
CI_RE de `planta_06` en Misión 3 bajó de 1.95 a 0.73 (dentro del rango
normal) solo por el cambio de qué píxeles exactos sobreviven — la
inestabilidad de CI_RE ante cambios menores de máscara es, en sí misma,
evidencia de que no es una métrica confiable bajo este nivel de
saturación. `planta_08` en Misión 3 se mantuvo alta (2.25,
`pct_RE_saturado`=66.9%) — visualmente (`planta_08_2026-07-20_CI_RE.png`)
los pocos píxeles no saturados que sobreviven se concentran en dos
racimos de hojas en los extremos superior e inferior, no en el centro de
la planta — consistente con un efecto de geometría de iluminación (esas
hojas en un ángulo distinto al sol/cámara) contaminando la muestra, no
con clorofila real.

### GNDVI y NDVI ahora tienen el mismo tratamiento que CI_RE

`graficar_boxplot_distribucion()` ya no está hardcodeada a CI_RE (acepta
`indice=...`), y `procesar_una_toma()` guarda `_px.npy` para CI_RE,
GNDVI y NDVI. `ejecutar_pipeline.py` genera serie+heatmap+boxplot para
los tres. Ver `salidas/serie_GNDVI.png`, `heatmap_GNDVI.png`,
`boxplot_GNDVI.png` (principal), y los equivalentes `_NDVI` y `_CI_RE`
(apoyo).

### Verificación de coherencia fisiológica (verificado, con reservas documentadas)

Con GNDVI como métrica principal, el resultado final es internamente
coherente en varios aspectos:
- Rango angosto y plausible (0.44-0.55) para plántulas de vivero sin
  síntomas visibles de estrés en las fotos RGB — nada cerca de valores
  de clorosis severa (~0.2-0.3).
- Ranking de plantas relativamente ESTABLE entre visitas (`planta_02`
  consistentemente la más verde; `planta_06`/`07`/`08` consistentemente
  las más bajas) — el patrón esperable si refleja diferencias reales
  entre plantas, en vez de ruido de captura puro.
- NDVI sale uniformemente alto (0.71-0.78) con poca diferenciación entre
  plantas — coherente con el techo de saturación de NDVI bien documentado
  en teledetección para vegetación densa y sana, no un fallo del cálculo.
- CI_RE queda descartado como señal principal por las razones ya vistas.

**Patrón temporal — CERRADO, con veredicto final (ver "Conclusión
final de esta comparación preliminar" más abajo)**: GNDVI SUBE de
Misión 1 (2026-07-06) a Misión 2 (2026-07-14) en las 8 plantas SIN
excepción (subida entre +0.003 y +0.050), y luego baja o se aplana
hacia Misión 3 (2026-07-20) en 6 de las 8 (bajada entre -0.002 y
-0.034) — NO es el declive monótono desde la Misión 1 que se
esperaría de una acumulación simple de estrés por Cd a lo largo del
tiempo. Se investigó si esto se explica por iluminación:

- Confirmado con 4 señales de cámara independientes (irradiancia, ISO,
  ganancia, Light Value EXIF): la Misión 1 fue la sesión con MÁS luz
  llegando al sensor, la Misión 3 la de MENOS. Victor recuerda de campo
  que la Misión 1 fue en realidad el día más nublado de los tres — a
  primera vista contradictorio, pero se reconcilia bien con el montaje
  (techo, luz solo lateral): un cielo nublado brillante entrega más luz
  DIFUSA a una zona sombreada que un cielo despejado, que concentra su
  energía en el haz directo que el techo bloquea. La estabilidad de la
  irradiancia dentro de la Misión 1 (~8% CV entre las 8 plantas) es
  consistente con una capa de nubes uniforme, no con sol intermitente.
- Esto implica que la Misión 1 (difusa) y las Misiones 2-3 (más
  directas, aunque igual laterales) no solo difieren en CANTIDAD de
  luz, sino en TIPO — y el tipo de iluminación (difusa vs. directa)
  afecta los índices de vegetación por vías conocidas en teledetección
  independientes de clorofila: luz difusa da sombreado uniforme dentro
  del dosel (sin efecto hotspot, sin sombras marcadas); luz directa
  genera sombras propias entre hojas más fuertes, y el filtro de sombra
  de `mascara_hoja()` (descarta el percentil inferior de NIR) termina
  quedándose con una muestra de hoja sesgada de forma distinta según
  cuánto contraste luz/sombra haya en la toma. Como las 8 plantas se
  fotografían bajo el mismo techo en la misma sesión, este efecto
  aplica por igual a las 8 — es un factor de MISIÓN, no de planta.
- **Prueba adicional, control vs. tratadas** (calculada sobre
  `indices_maestro.csv`, las 24 filas): si el salto Misión1→2 fuera
  predominantemente cadmio, se esperaría que los 2 controles sin Cd
  (`planta_01`, `planta_06`) se comportaran distinto del grupo tratado.
  No es así. Alza GNDVI Misión1→2 promedio: +0.043 en controles vs.
  +0.019 en tratadas. Baja GNDVI Misión2→3 promedio: -0.012 en
  controles vs. -0.013 en tratadas — esencialmente indistinguibles (y
  con solo 2 plantas control, cualquier diferencia entre esos números
  no es estadísticamente interpretable de todas formas). Más
  contundente que el promedio: **`planta_06` (control, SIN cadmio) es
  la planta con el GNDVI promedio MÁS BAJO de las 8** (0.467 — ver
  ranking arriba), justo lo opuesto de lo que predeciría "cadmio baja
  clorofila" para un control sin cadmio. El otro control, `planta_01`,
  queda a la mitad de la tabla (0.502, puesto 4 de 8). Las 6 plantas
  tratadas se reparten en TODO el rango observado, desde la más alta
  del grupo (`planta_02`, 0.535) hasta valores tan bajos como los
  controles (`planta_07` 0.474, `planta_08` 0.473). No hay ninguna
  separación limpia entre grupo control y grupo tratado.
- **No se puede separar, con este dataset, cuánto del salto Misión1→2
  es clorofila real (Cd) y cuánto es este efecto de tipo de iluminación**
  — ambas explicaciones predicen una diferencia entre la Misión 1 y las
  otras dos, por mecanismos distintos, y no hay panel de calibración
  para aislarlas. Pero la prueba control-vs-tratadas de arriba va más
  allá de "no se puede separar": el patrón observado ni siquiera es
  consistente con que el cadmio sea el factor dominante, esté o no
  mezclado con el efecto de iluminación. Esto no es una falla del
  pipeline, es un límite estructural de los datos (igual que el
  Problema B) — ver "Conclusión final de esta comparación preliminar"
  más abajo para el veredicto completo.

---

## Conclusión final de esta comparación preliminar (2026-08-13)

Con las 24 tomas procesadas, los problemas metodológicos diagnosticados
y resueltos (Problema A en sus tres vueltas, Problema B) y la
verificación de coherencia fisiológica cerrada arriba, el veredicto
para este dataset de 3 visitas es:

**Este dataset, tal como está, NO permite establecer si existe una
relación entre la variabilidad de clorofila (vía GNDVI/CI_RE) y el
cadmio aplicado.** No es que el pipeline esté mal — está verificado
extremo a extremo (ver más abajo) — sino que hay límites estructurales
de los datos de campo que ningún ajuste de software puede resolver:

1. **Confusión iluminación-clorofila entre misiones.** La Misión 1 se
   capturó bajo un tipo de luz (difusa, cielo nublado) sistemáticamente
   distinto al de las Misiones 2-3 (más directa), por la geometría del
   montaje (techo, luz solo lateral, sin panel de calibración). Ese
   cambio de TIPO de luz — no solo cantidad — puede mover los índices
   de vegetación por sí solo, independientemente de cualquier cambio
   real de clorofila. No hay forma de descontarlo sin panel de
   calibración o fuente de luz controlada, y no se capturó ninguna de
   las dos.
2. **Sin separación control-vs-tratada, y sin relación dosis-respuesta.**
   Si el cadmio fuera el factor dominante, los 2 controles sin Cd
   deberían distinguirse del grupo tratado. No ocurre: `planta_06`
   (control) tiene el GNDVI promedio MÁS BAJO de las 8 plantas, y las 6
   plantas tratadas se reparten en todo el rango observado (ver "Prueba
   adicional, control vs. tratadas" arriba). Con el mapeo real de dosis
   ahora documentado (sección "Diseño experimental" arriba), esto se
   pudo verificar de forma más precisa: dentro del gradiente completo de
   cacao Nacional (0-3 µg/L), la correlación dosis-GNDVI es r=-0.20
   (n=5, no distinguible de ruido) y en CCN51 el patrón es plano
   (0.467→0.474→0.473). La VARIEDAD (Nacional vs. CCN51, brecha de
   0.037) separa más que la dosis dentro de cada grupo. La variación
   entre plantas parece dominada por algo distinto del tratamiento
   (variedad, vigor individual, posición bajo el techo) — no se puede
   aislar un efecto de cadmio con esta cantidad de réplicas por dosis.
3. **CI_RE, el índice más ligado al borde rojo (más sensible a
   clorofila en teoría), es el menos confiable en la práctica.** 23 de
   24 tomas quedan `CI_RE_confiable=False` porque la banda RE satura en
   61-98% de los píxeles de hoja dentro de la máscara (media 74.8% de
   saturación) — la mediana de CI_RE termina calculada sobre una
   muestra chica y sesgada hacia los pocos píxeles que no saturaron,
   no sobre la hoja en general. GNDVI (el índice que sí se pudo usar de
   forma estable) es más robusto pero también menos específico a
   clorofila que CI_RE — es un intercambio, no una solución completa.
4. **Sin calibración absoluta.** Todo lo anterior compara un índice
   RELATIVO (pseudo-reflectancia sin panel), nunca clorofila en
   µg/cm² ni reflectancia física comparable con otros estudios.

**Lo que el dataset SÍ mostró, con confianza razonable:**
- El pipeline de procesamiento (co-registro, corrección radiométrica,
  segmentación de hoja, cálculo de índices) corrió correctamente y de
  forma reproducible en las 24 tomas, sin errores, en su corrida final.
- Las 8 plantas están en un rango de GNDVI angosto y fisiológicamente
  plausible para plántulas sanas de vivero (0.436-0.545), sin señales
  de clorosis severa (que se vería más cerca de 0.2-0.3).
- Hay diferencias reales y estables ENTRE plantas (ranking consistente
  entre visitas: `planta_02` siempre la más alta, `planta_06`/`07`/`08`
  siempre las más bajas), pero esas diferencias no se alinean con el
  diseño control-vs-tratada ni con la dosis de cadmio — se alinean más
  con la VARIEDAD (Nacional vs. CCN51) — apuntan a variabilidad
  varietal/individual, no a un efecto de tratamiento detectable con
  este diseño.

**Recomendación para continuar el estudio** (fuera del alcance de esta
carpeta, para que la directora decida): llevar panel de calibración
radiométrica al campo (rompe la confusión de iluminación entre
misiones), aumentar el número de plantas control, y/o programar visitas
bajo condiciones de cielo más similares entre sí.

**Entregable**: `presentacion_ExperimentoArchidona_v2.html` (+ `presentacion_ExperimentoArchidona_v2.pdf`,
mismo contenido) es la versión vigente — informe técnico de 12
secciones para PhD. Jenny Ruales e Ing. Carolina Ramos, con fórmulas
tipo LaTeX, fotos reales del DJI Mavic 3M (dron + módulo de cámara,
fuente ag.dji.com/mavic-3-m), fotos RGB reales del montaje, tabla de
dosis/variedad de cadmio, los 9 gráficos comparativos completos
(GNDVI/NDVI/CI<sub>RE</sub>, CI<sub>RE</sub> al final), y los mapas de
las 8 plantas × 3 misiones en matriz (72 mapas). `presentacion_directora.html`
(sin `_v2`) se conserva como BORRADOR de la versión anterior — no
editar, es historial, no el entregable activo. Los datos completos
siguen en `pipeline/salidas/` (`indices_maestro.csv` + 81 figuras PNG).

---

## Análisis estadístico más allá de la mediana (2026-08-27)

Victor preguntó si la mediana estaba ocultando algo. Se corrió
`06_estadisticas_avanzadas.py` sobre los 28.8 millones de píxeles de hoja.
**Refuerza el veredicto de arriba, no lo cambia — pero lo vuelve
cuantitativo.** Cinco hallazgos:

1. **La mediana sí oculta muchísimo, pero no una señal de cadmio.** La SD
   dentro de UNA sola foto (0.110) es prácticamente igual al rango completo
   de las 8 medianas (0.109) — la variación de hoja a hoja dentro de una
   planta es tan grande como toda la diferencia entre plantas. Ver
   `est_distribuciones.png`.

2. **Las colas no aportan información nueva.** Se revisó si el estrés
   temprano (que afectaría primero a algunas hojas) movía los percentiles
   bajos antes que la mediana: p10/p25/p75/p90 correlacionan con la mediana
   entre plantas a r=+0.84 a +0.99. La distribución sube o baja en bloque;
   no cambia de forma entre plantas. **Resultado negativo, pero verificado**
   — no queda esa piedra sin levantar.

3. **Descomposición de varianza — justifica GNDVI con números** (antes la
   elección era cualitativa):

   | Índice | entre misiones | entre plantas | residual |
   |---|---|---|---|
   | GNDVI | 15.3% | **70.1%** | 14.6% |
   | NDVI | 23.9% | 39.8% | 36.3% |
   | CI_RE | 35.8% | 20.5% | **43.7%** |

   GNDVI concentra el 70% de su varianza en la señal que interesa (entre
   plantas); CI_RE solo el 20%, y su componente dominante es el residual.
   Esto es la versión medible de "CI_RE es el más frágil".

4. **El efecto de las plantas es real y estable; simplemente no es el
   cadmio.** Al centrar por misión (restar la media de cada misión, que
   elimina el efecto de iluminación ya documentado como común a las 8), el
   ranking se mantiene con SD de solo 0.011 entre visitas. Las 5 Nacional
   quedan todas por encima de cero y las 3 CCN51 todas por debajo — pero
   dentro de cada variedad la dosis NO ordena las plantas. Ver
   `est_efecto_planta.png`, probablemente la figura más clara del proyecto.

5. **Potencia estadística — el dato más contundente**: el IC 95% de la
   correlación dosis-GNDVI en Nacional es **[-0.92, +0.83]**. Con n=5 el
   dataset es compatible con un efecto fuerte negativo Y con uno fuerte
   positivo. No es "el cadmio no tiene efecto"; es "este diseño no puede
   distinguir un caso del otro". Traducido a diseño futuro (80% potencia,
   α=0.05, SD residual = 0.0128):

   | Efecto a detectar | Plantas por grupo |
   |---|---|
   | brecha entre variedades (0.037) | 4 |
   | efecto intermedio (0.020) | 8 |
   | efecto de dosis observado (0.010) | **27** |

   Con el diseño actual (2 controles) el efecto mínimo detectable es 0.069
   — ni siquiera la brecha entre variedades llega. Esto convierte la
   recomendación "aumentar réplicas" en un número concreto.

**Hallazgo lateral que apoya la tesis de iluminación**: la asimetría de la
distribución de píxeles cambia de signo entre Misión 1 (+0.20) y Misiones
2-3 (−0.27, −0.19) en las 8 plantas a la vez. Un cambio fisiológico real no
se sincronizaría así entre plantas con tratamientos distintos; un cambio de
tipo de luz sí. Es evidencia de FORMA de la distribución, independiente de
la de tendencia central. Ver `est_asimetria.png`.

### Segunda ronda de métricas (2026-08-31) — `07_metricas_completas.py` + `08_figuras_metricas.py`

Victor pidió: medias por imagen, correlación cruzada con R², más estadísticos
(máx/mín/varianza/outliers), un reporte solo-métricas, y qué otras métricas
existen (mencionó incidencia/severidad de estudios biotecnológicos).

`07_metricas_completas.py` hace UNA pasada sobre los 24 cubos y calcula los 8
índices a la vez (64.6 M de píxeles resumidos). Cuatro resultados nuevos:

1. **Los 8 índices son en realidad ~3 mediciones.** Matriz R² (nivel píxel /
   nivel toma):
   - familia verde: GNDVI ↔ CI_green R²=0.80 / 0.96
   - familia borde rojo: NDRE ↔ CI_RE ↔ MSR_RE R²=0.93-0.99
   - **entre familias: R²≈0.00** (GNDVI vs. NDRE = 0.000)

   Esto obliga a matizar la elección de GNDVI documentada arriba: **no es una
   versión más estable de lo mismo que CI_RE, mide otra cosa**. Al perder
   CI_RE por saturación se perdió un eje de información independiente, no uno
   redundante. Caveat: la matriz de píxel exige los 8 índices finitos, lo que
   excluye todo píxel con RE saturada — queda sobre el 7% no saturado.

2. **Incidencia / severidad** (fitopatología aplicada al píxel): umbral = p25
   de los controles de esa misma misión; incidencia = % de píxeles bajo el
   umbral; severidad = cuánto por debajo. Separan lo que la mediana mezcla.
   **Ojo — resultado que NO sobrevive:** da r=+0.55 con la dosis (índice de
   afectación r=+0.62), dirección esperada y más fuerte que la mediana
   (−0.20), y las 2 plantas de dosis máxima quedan 1ª y 2ª. Pero: IC95%
   [−0.58, +0.97], permutación exacta p=0.267, el pico de CCN51 cae de 42.1%
   a 31.0% al quitar la toma `planta_08`/M3 (ya marcada anómala, 66.9% RE
   saturada), y van **6 métricas probadas contra los mismos 5 puntos** —
   P(al menos una con p<0.27 por azar) = 0.85. Es hipótesis, no hallazgo.
   Si alguien retoma esto, medirlo con réplicas, no re-analizar estos datos.

3. **I de Moran** (agrupamiento espacial, bloques de 16 px): GNDVI 0.80,
   NDVI 0.74, CI_RE 0.60. Confirma que la dispersión de GNDVI dentro de una
   planta es estructura foliar real, no ruido de píxel. El valor bajo y muy
   variable de CI_RE (0.42-0.94) es coherente con que la saturación elimina
   píxeles de forma espacialmente irregular.

4. **Outliers de Tukey**: GNDVI 0.8%, NDVI 3.1%, CI_RE 6.2% — otro ranking
   independiente que coincide con el de fiabilidad.

**Sobre mín/máx**: se calculan y están en el CSV, pero no son interpretables
(máx de CI_green = 90.3 con p99 = 5.7; son píxeles con denominador cerca de
cero). Usar p01/p99 como extremos prácticos.

**Entregable**: `anexo_estadistico_Archidona.html` + `.pdf` — reporte SOLO de
métricas y diagramas, sin narrativa del experimento, con una sección 02 que
explica cómo leer cada métrica. No reemplaza a
`presentacion_ExperimentoArchidona_v2.html`, lo acompaña.

**Pendiente**: estas 6 figuras y sus números NO están todavía en
`presentacion_ExperimentoArchidona_v2.html`. Victor dijo que iba a enviar
ese documento a la directora, así que no se modificó sin preguntar. Si se
incorporan, los puntos que se afinarían son: el r=−0.20 de la sección 10
(agregarle el IC), la justificación de GNDVI en la sección 07 (hacerla
cuantitativa) y la recomendación 2 de la sección 12 (poner el número 27).

---

## Qué se necesita hacer ahora, en orden

1. ~~Correr `test_diagnostico_completo.py` sobre tomas representativas~~
   — HECHO (Misión 1 y Misión 3, ver arriba).
2. ~~Diseñar y aplicar el arreglo para el Problema A~~ — HECHO (criterio
   CI_RE agregado a `mascara_hoja()`). Falta solo la revisión visual
   del lote completo (paso 4).
3. ~~Decidir el Problema B~~ — HECHO: es un límite estructural real,
   se documenta y se acepta, no se ajusta `UMBRAL_SATURACION`.
4. ~~Confirmar la Misión 4~~ — HECHO: no se procesa (solo RGB en la
   escalera ese día; las 7 tomas MS que sí existen son de un vuelo de
   dron de otra etapa del estudio, sobre árboles adultos distintos).
   Esta comparación preliminar cubre 3 misiones (24 tomas), no 4.
5. ~~Correr `ejecutar_pipeline.py` sobre las 24 tomas~~ — HECHO, tres
   veces (antes del filtro de blob; después del filtro de blob con
   `area_prop_min=0.15`; y la versión final con `area_prop_min=0.12` +
   apertura extra + mapas GNDVI/NDVI individuales). Sin errores en
   ninguna toma, en ninguna de las tres corridas.
6. ~~Revisar `heatmap_CI_RE.png`, `boxplot_CI_RE.png`, `serie_CI_RE.png`~~
   — HECHO, reveló la anomalía de `planta_06`/`planta_08` que llevó al
   arreglo del filtro de tamaño de blob y a la decisión de reportar
   GNDVI como índice principal (ver "Problema A, segunda vuelta").
   `serie_GNDVI.png`, `heatmap_GNDVI.png`, `boxplot_GNDVI.png` y los
   equivalentes `_NDVI` ya existen, generados por `ejecutar_pipeline.py`
   igual que los de CI_RE (ya no hace falta regenerarlos aparte).
7. ~~Revisar los `*_CI_RE.png` individuales~~ — HECHO parcialmente:
   confirmado que su aspecto disperso/fragmentado (arriba se ve más
   "completa" la hoja que abajo) es sobre todo el Problema B (saturación
   de RE, NO un problema de máscara) — comparar
   `planta_06_2026-07-20_GNDVI.png` (silueta completa) contra
   `planta_06_2026-07-20_CI_RE.png` (misma máscara, fragmentos dispersos)
   lo muestra directamente. Los mapas `*_GNDVI.png`/`*_NDVI.png`
   individuales (24 cada uno, nuevos) son más útiles que los de CI_RE
   para revisar visualmente si la máscara está comiendo hoja real, ya
   que no tienen ese ruido de saturación encima. Falta la revisión
   sistemática de las 24 tomas una por una (solo se revisó un puñado).
8. ~~Recorte manual grueso por planta~~ — PROBADO Y DESCARTADO (ver
   "Problema A, segunda vuelta"): con márgenes de 150-400 px alrededor
   de la máscara ya detectada, el fondo colado conocido de `planta_06`
   siempre queda parcial o totalmente DENTRO del rectángulo (está
   geométricamente cerca de donde también hay hoja real). No hay margen
   que rescate hoja real sin reabrir el Problema A. Se quedó con
   `area_prop_min=0.12` como compromiso, con el trade-off cuantificado
   documentado ahí (pierde 5-23% de píxeles, baja GNDVI_mediana 0.00-0.03).
9. ~~Entregar los datos procesados a la directora~~ — HECHO
   (2026-08-13): estos archivos (`indices_maestro.csv`,
   `serie_GNDVI.png`, `heatmap_GNDVI.png`, `boxplot_GNDVI.png`, los
   equivalentes `_CI_RE` y `_NDVI`, y los 72 mapas individuales
   `*_CI_RE.png`/`*_GNDVI.png`/`*_NDVI.png`) son la base de datos
   completa. Con el análisis ya cerrado (ver "Conclusión final" arriba),
   se generó además `presentacion_directora.html` — la única excepción
   a la regla de "sin reporte/presentación", motivada por haber llegado
   a un veredicto final, no por abandonar la regla en general.
   Revisado el mismo día a pedido explícito: tipografía más legible
   (Source Serif 4 + Source Sans 3 + IBM Plex Mono, sin cursivas en
   títulos), destinatarios corregidos a PhD. Jenny Ruales e Ing.
   Carolina Ramos, título cambiado a "Análisis preliminar de
   correlación índices de vegetación - clorofila - cadmio", y
   reestructurado como informe técnico de 12 secciones que expone
   índices/fórmulas/espectro/cámara/metadatos/pipeline ANTES de llegar
   al veredicto de cadmio — no lo abre con la conclusión.
10. ~~Reconciliar clima de Misión 1 vs. metadatos~~ — RECONCILIADO (no
    contradictorio): Victor confirma que la Misión 1 fue el día más
    nublado (con lluvia). Los metadatos (4 señales independientes:
    ganancia, irradiancia, ISO, Light Value EXIF) dicen que fue la
    sesión con MÁS luz en el sensor. Ambas cosas son ciertas a la vez
    por el montaje con techo y luz solo lateral — un cielo nublado
    brillante entrega más luz difusa a una zona sombreada que un cielo
    despejado (el techo bloquea el haz solar directo). Ver "Patrón
    temporal" en la sección de coherencia fisiológica arriba: esto NO
    resuelve si el salto de GNDVI Misión1→2 es clorofila real o efecto
    de tipo de iluminación (difusa vs. directa) — sigue sin poder
    separarse con este dataset, pero ya no es una contradicción sin
    explicar.
11. ~~Verificar coherencia fisiológica con veredicto final~~ — HECHO
    (2026-08-13): ver "Conclusión final de esta comparación preliminar"
    arriba. Veredicto: el dataset de 3 visitas NO permite establecer
    una relación clorofila-cadmio, por la combinación de (a) confusión
    de iluminación entre misiones, (b) ausencia de separación
    control-vs-tratada (el control `planta_06` tiene el GNDVI más bajo
    de las 8 plantas) y (c) fragilidad de CI_RE bajo saturación de RE.
    Presentación generada para la directora; pipeline re-auditado
    completo (un docstring desactualizado corregido en
    `01_preprocesamiento.py`, sin bugs de comportamiento encontrados).
12. ~~Segunda ronda de observaciones sobre `presentacion_directora.html`~~
    — HECHO (2026-08-14): a pedido explícito, ese archivo se conservó
    intacto como BORRADOR y las observaciones se aplicaron sobre una
    copia nueva, `presentacion_ExperimentoArchidona_v2.html` (entregable vigente
    desde ahora). Cambios: fórmulas en formato tipo LaTeX (bloque de
    ecuaciones numeradas); esquema del dron y del módulo de cámara (5
    lentes); corregido el traslape de etiquetas en el diagrama de
    espectro; 2 fotos RGB reales del montaje (sin máscara) + explicación
    en texto llano de "ganancia"/ISO; tabla real de dosis de cadmio y
    variedad (Nacional/CCN51) por planta, agregada también a "Diseño
    experimental" arriba; tabla de metadatos simplificada y ampliada;
    sección de radiometría (irradiancia/reflectancia) agregada antes del
    panel, más una explicación breve de la ruta a clorofila absoluta;
    eliminado el término "blob" (ahora "región"/"mancha"); ejemplo real
    de máscara agregado a la sección de píxel→índice; CI_RE renderizado
    con subíndice matemático (CI<sub>RE</sub>) en todo el documento;
    orden de resultados cambiado a GNDVI, NDVI, CI_RE (antes CI_RE iba
    segundo); mapas individuales ampliados de 2 a las 8 plantas,
    recortados a la máscara y organizados en matriz secuencial (planta ×
    índice); discusión extendida con el análisis dosis-respuesta real
    (sección "Diseño experimental" arriba) y el hallazgo de que la
    variedad separa más que la dosis.
13. ~~Tercera ronda de observaciones + versión PDF~~ — HECHO
    (2026-08-14), sobre `presentacion_ExperimentoArchidona_v2.html` (el borrador
    de la v1 sigue sin tocarse):
    - **Esquema del dron → fotos reales**: se reemplazaron los SVG
      ilustrativos por 2 fotos reales del DJI Mavic 3M obtenidas de
      `ag.dji.com/mavic-3-m` (una del dron completo, otra del módulo
      con los 4 lentes multiespectrales en fila — confirmó que el
      layout real es una fila, no una grilla 2×2 como asumía el
      esquema anterior). Esto también resolvió un bug de traslape:
      un `<svg width="100%" height="auto">` sin `aspect-ratio` CSS
      colapsaba mal la altura del contenedor en el render usado para
      capturas, haciendo que el texto de abajo se superpusiera. Con
      imágenes reales (dimensiones intrínsecas reales) no vuelve a
      pasar.
    - **Radiometría ampliada** de 3 a 6 conceptos, en cadena física
      completa: irradiancia → reflectancia → geometría/BRDF →
      radiancia → nivel digital (DN) → saturación. El de geometría
      conecta directo con la discusión de luz difusa/directa.
    - **Mapas por planta, las 3 misiones**: antes solo se mostraba
      Misión 1; ahora la sección 09 tiene los 72 mapas (8 plantas × 3
      misiones × 3 índices) en una matriz por planta (filas=misión,
      columnas=índice) — se regeneraron como JPEG recortado a la
      máscara (antes PNG) para mantener el archivo liviano.
    - **Texto justificado** (`text-align:justify` + `hyphens:auto`,
      `lang="es"` en `<main>`) en HTML y PDF.
    - **`presentacion_ExperimentoArchidona_v2.pdf`** generado con Chrome headless
      (`--print-to-pdf`) desde el mismo HTML. Se agregó un bloque
      `@media print` dedicado: fuerza paleta clara (ignora modo oscuro
      del SO), oculta el nav pegajoso, evita cortar figuras/tablas
      entre páginas, y — dos bugs encontrados y corregidos en el primer
      PDF de prueba — (a) las tablas anchas se cortaban en vez de
      envolver el texto (`white-space:normal` en impresión) y (b) el
      diagrama de flujo de la máscara (flex con `flex-grow`) se
      renderizaba con cajas gigantes de espacio vacío en modo columna;
      en impresión ahora es una lista simple sin flexbox. Verificado
      visualmente, las 33 páginas, antes de darlo por bueno.
14. ~~Limpieza final antes de enviar a la directora~~ — HECHO
    (2026-08-18). Victor renombró el entregable a
    `presentacion_ExperimentoArchidona_v2.html`/`.pdf` (nombre
    actualizado en todo este documento). Se encontraron y corrigieron
    tres restos de lenguaje interno que no correspondían en un reporte
    final: (a) la insignia "Versión 2 — en revisión" en el encabezado
    (eliminada, junto con el CSS que ya no se usa); (b) el párrafo de
    la sección 10 que decía "Victor recuerda que..." (reescrito en
    tercera persona: "Según el registro de campo..."); (c) una
    contradicción real en la sección 05 — el texto decía "tres
    conceptos de radiometría" y en la oración siguiente "seis
    conceptos", resto de una edición anterior que agregó los tres
    conceptos nuevos sin quitar la frase vieja — fusionado en una sola
    introducción coherente. Se revisó el resto del documento sección
    por sección buscando párrafos mal conectados; no se encontró nada
    más. Nota: el PDF anterior (`presentacion_directora_v2.pdf`) quedó
    huérfano tras el renombrado — sigue en el disco pero desactualizado,
    pendiente de que Victor decida si lo borra.

### Tercera ronda: explicaciones simples + evaluacion de segmentacion (2026-08-31)

Victor pidio (a) explicar las metricas de forma mas simple y (b) si hay otro
modelo de segmentacion ademas de SAM2, e incorporarlo si SAM2 es el mejor.

**Metricas nuevas** (en `06_estadisticas_avanzadas.py`):
- d de Cohen contra los controles de la misma mision: la planta mas separada
  es `planta_02` con d=+0.46; el resto entre -0.18 y +0.20. **Todas las
  diferencias entre plantas son "chicas" o "despreciables" en la escala
  estandar.** Es la forma mas directa de comunicar la magnitud real.
- Distancia de Wasserstein contra los controles: 0.010 a 0.050 unidades de
  GNDVI. Contexto: la dispersion DENTRO de una sola planta es 0.110.
- ICC (repetibilidad): 0.59 crudo, **0.77 quitando el efecto de mision**. La
  diferencia es exactamente la repetibilidad que se pierde por iluminacion.

**Segmentacion: GrabCut evaluado y DESCARTADO** (`09_segmentacion.py`).
Se probaron tres inicializaciones y las tres fallan, verificado visualmente:
  1. rectangulo central -> mete media lona (planta_08/M1: 1.33 M px contra
     294 k de la mascara espectral)
  2. prior de NDVI -> peor (IoU 0.11-0.18). Previsible: NDVI fondo=0.697 vs
     hoja=0.715, sembrar con NDVI es sembrar el error
  3. prior de CI_RE -> sigue fallando (IoU 0.00-0.68)

**La causa no es la inicializacion, es la imagen de entrada**: GrabCut agrupa
por COLOR, y en el falso color NIR-RE-R la lona es marron-rojiza y la planta
roja-anaranjada (poco contraste), mientras el gradiente de iluminacion sobre
la lona abarca MAS variacion de color que la que separa planta de fondo.
Cualquier metodo que agrupe color por pixel incorporara fondo.

Esto acota el problema para quien retome SAM: hace falta un modelo con
rasgos APRENDIDOS de objeto y borde, no estadistica de color. El backend
`segmentar_sam()` esta implementado y se activa solo si hay torch + pesos
(no estan instalados). **La mascara espectral sigue siendo la mejor
disponible** -- es la unica evaluada que no incorpora fondo.

NOTA para el futuro: la objecion original de CLAUDE.md contra SAM (habria
que registrar la camara RGB) NO aplica -- se le puede dar un falso color
construido con las bandas YA co-registradas, que es lo que hace
`falso_color()`. Lo que si queda demostrado es que el contraste de ese falso
color es debil, y eso es un problema real para cualquier segmentador.

**Entregable**: `anexo_estadistico_Archidona.html` + `.pdf` ampliado --
seccion 02 reescrita en lenguaje simple con figura de ejemplos sinteticos
(`met_explicativo.png`), y seccion 10 nueva con la evaluacion de segmentacion.

### Cuarta ronda: segmentar en RGB y transferir al cubo MS (2026-09-01)

Estrategia propuesta por Victor: segmentar sobre la foto RGB (donde lona azul
y hoja verde se separan trivialmente) y transferir la mascara al stack MS.
Implementada en `11_mascara_rgb.py`. **Funciona**, con matices importantes.

**Entorno GPU instalado y verificado**: torch 2.11.0+cu128 sobre RTX 5060
Laptop (Blackwell, sm_120, 8 GB). Requeria cu128 -- los builds cu121/cu124
no traen kernels sm_120. Python 3.14 tiene wheels. SAM2 1.1.0 desde PyPI;
checkpoints en `modelos/` (small 184 MB, base_plus 324 MB, NO versionar).
SAM2 corre a 0.3 s/imagen con 0.67 GB de VRAM.

**EL PASO QUE FALTABA -- registro.** RGB y MS NO estan co-registrados: son
sensores fisicos distintos con campo de vision distinto. El RGB (5280x3956)
es MAS AMPLIO; el marco MS (2592x1944) es un recorte central que cubre ~84%
del ancho del RGB, con escala ~1.63 -- NO 2.04, que es la razon de pixeles y
da un resultado incorrecto. ECC falla (correlacion 0.02) porque parte de la
identidad y la escala es muy distinta; SIFT + RANSAC si resuelve, con 33-341
inliers segun la toma (mediana 102). Validado visualmente: hojas, maceta y
arrugas de la lona coinciden, con flecos de pocos px por paralaje.

**Que segmentador.** Se comparo ExG (exceso de verde, Otsu) contra SAM2:
- SAM2 con caja: scores 0.89-0.98, funciona bien -- pero **rellena los huecos
  entre hojas**, y esos huecos son maceta, tierra y sombra. SAM2 segmenta EL
  OBJETO PLANTA; aqui se necesitan PIXELES DE HOJA. Son preguntas distintas.
- SAM2 con 24 puntos + 8 negativos: peor (score 0.27, fragmentada). Demasiados
  prompts se estorban.
- ExG: sigue el borde de cada hoja. **Es el adecuado para este proposito.**
SAM2 seria la opcion correcta si se quisiera medir area de dosel o crecimiento.

**Bug propio, detectado y corregido**: la primera version de
`segmentar_rgb_exg()` se quedaba con la region conectada mayor y reproducia
exactamente el defecto de la mascara espectral -- planta_03/M2 caia a 1.6%
del encuadre contra 9.0% en M1. Como ExG ya excluye la lona de forma fiable,
ese filtro sobra: basta un area minima absoluta.

**Resultado sobre las 24 tomas** (`comparacion_mascara_rgb.csv`):
IoU medio con la mascara espectral 0.57, area x0.75, correlacion de GNDVI
r=0.818. Verificado sobre color real: NINGUNA de las dos mascaras mete lona;
la RGB sigue mejor el contorno de hoja individual.

**Las conclusiones del estudio NO cambian** -- y esto es una comprobacion de
robustez valiosa:

| | mascara espectral | mascara RGB |
|---|---|---|
| r dosis-GNDVI (Nacional) | -0.200 | -0.181 |
| brecha Nacional - CCN51 | +0.0374 | +0.0361 |
| planta con GNDVI mas bajo | planta_06 (control) | planta_06 (control) |

**PERO hay un efecto secundario que hay que tener en cuenta**: la
descomposicion de varianza empeora con la mascara RGB (entre plantas
70.1% -> 41.5%, entre misiones 15.3% -> 51.6%). Explicacion probable: el
umbral de Otsu sobre ExG se recalcula por imagen, asi que la composicion de
la mascara depende de la iluminacion de esa foto RGB; ademas el registro de
la Mision 2 es el mas debil (33-65 inliers contra 233-341 en la Mision 3).
Es decir: **la via RGB resuelve el Problema A pero NO la confusion de
iluminacion, y puede agravarla.** Para el objetivo del estudio eso importa
mas que la calidad del contorno.

RECOMENDACION: usar la via RGB si lo que interesa es un contorno de hoja
limpio (area foliar, mapas por planta). Mantener la mascara espectral para
las comparaciones entre misiones hasta que se resuelva la parte de
iluminacion con panel de calibracion.

### Quinta ronda: limpieza del framework + eleccion del modelo de segmentacion (2026-08-31)

Victor pidio (a) limpiar `pipeline/` dejando solo lo que se uso en la
presentacion final, (b) dejar los modelos de SAM2 dentro del framework y
(c) generar las mascaras y comparar contra las anteriores, SOLO mascaras,
sin indices, para fijar la tecnica de segmentacion antes de volver a medir.

**Limpieza (7,7 GB liberados).** Se borraron `salidasV1/` (9 tomas),
`salidasV2/` (13), `salidasV3/` (24, solo CI_RE) -- corridas parciales
anteriores, todas superadas por `salidas/` -- mas
`salidas_diagnosticoV1/`, `__pycache__/` y los scratch de diagnostico de
`salidas/` (`_tmp_ref.csv`, `_diag_*.png`, `_sam_test.npy`, `_sam_best.npy`,
`_H_test.npy`). Ninguno estaba referenciado por codigo (verificado con grep).
**Se CONSERVAN los 24 `_cubo.npy` (3,5 GB)** aunque no aparezcan en la
presentacion: son la entrada de los scripts 07, 11 y 12, y regenerarlos
exige recorrer los TIFF crudos otra vez. Borrarlos solo si se acepta ese
costo. Queda huerfano en la raiz `presentacion_directora_v2.pdf` (nombre
previo al renombrado), pendiente de decision de Victor.

**Scripts nuevos**: `12_evaluacion_mascaras.py` (genera y mide las 4
mascaras de las 24 tomas, 131 s con SAM2 en GPU) y `13_figuras_mascaras.py`
(las 4 figuras `fig_mascaras_*.png`). Las mascaras quedan en
`salidas_mascaras/` como npz con `np.packbits` -- 24 tomas x 4 metodos +
la referencia de color en 2,6 MB.

**Como se mide sin verdad de campo.** No hay mascaras anotadas a mano, asi
que se construyo una REFERENCIA DE COLOR sobre el RGB, independiente de
los cuatro metodos y calibrada midiendo el histograma de tono (no un valor
teorico): `FONDO_SEGURO` = H 100-135, S>50 (lona azul, 60-67 % del
encuadre; el pico de tono cae en H 102-109 en las TRES misiones, o sea que
la referencia no se mueve con la iluminacion); `HOJA_SEGURA` = H 25-90,
S>50, V>30 (6-10 %); el resto (~25 %: maceta gris, reflejo especular,
sombra profunda) queda como AMBIGUO y no juzga. De ahi salen
`contaminacion` (% de la mascara que es lona -- evidencia dura) y
`recobrado` (% del verde inequivoco capturado -- limite INFERIOR, porque
la hoja en sombra cae en AMBIGUO). La referencia es de color y por tanto
favorece a los metodos que miran color: por eso no se uso como veredicto
unico, sino junto con estabilidad entre visitas, IoU cruzada e inspeccion
visual. Todas las mascaras se comparan CRUDAS (la espectral con
`pct_sombra=0, pct_especular=100`) para aislar segmentacion de usabilidad.

**Resultado sobre las 24 tomas** (`evaluacion_mascaras.csv`):

| metodo | % encuadre | contaminacion lona | pureza | recobrado | CV area |
|---|---|---|---|---|---|
| espectral (actual) | 13,1 | **11,2 %** | 75,6 % | 81,0 % | 12,8 % |
| ExG sobre RGB | 10,6 | **0,01 %** | 98,8 % | 84,8 % | 16,3 % |
| SAM2 sobre RGB | 14,4 | 3,8 % | 85,5 % | 98,8 % | 12,8 % |
| SAM2 ∩ ExG | 10,5 | 0,01 % | 99,0 % | 84,6 % | 16,3 % |

1. **El Problema A NO estaba resuelto.** La mascara espectral incorpora
   11,2 % de lona en promedio y hasta **27,8 %** (`planta_08`/M3). El
   arreglo de la tercera vuelta (`erosion_extra=2`) corta hilos delgados,
   pero no una lengueta ancha: en `planta_08`/M3 sobrevive una mancha
   conectada de 80.466 px de lona pura, verificada a ojo sobre color real
   (`fig_mascaras_zoom.png`, textura de plastico con arrugas, sin hoja).
   Las tres vueltas del Problema A se diagnosticaron sobre indices y
   componentes conectados; ninguna lo habia medido contra color real.
2. **La contaminacion espectral CRECE con la mision**: 7,6 % (M1) ->
   10,3 % (M2) -> 15,6 % (M3), r=+0,59. Es una via por la que la
   iluminacion entra en los resultados que NO es la radiometrica ya
   documentada: cambia la COMPOSICION de la mascara, no solo el valor de
   los pixeles. Los umbrales de Otsu de NDVI/GNDVI/CI_RE se recalculan por
   toma, asi que a menor contraste luz-fondo mas lona pasa el corte.
3. **El hibrido SAM2 ∩ ExG no aporta nada** (IoU 0,995 con ExG solo).
   SAM2 no quita practicamente nada que ExG hubiera incluido, o sea que
   en estas tomas ExG no recoge verde fuera de la planta. Resultado
   negativo limpio: **la recomendacion se simplifica a ExG a secas**, sin
   torch, sin GPU y sin los 508 MB de checkpoints.
4. **SAM2 confirma lo de la cuarta ronda**, ahora con numeros: scores
   0,88-0,98 y recobrado 98,8 % (el mejor), pero 3,8 % de lona y 85,5 %
   de pureza porque rellena los huecos entre hojas. Visible directamente
   en `fig_mascaras_comparacion.png`: el interior oscuro de la maceta
   queda dentro de la mascara de SAM2 y fuera de la de ExG.

**El contrapeso honesto, y no es menor.** ExG gana en contaminacion y
pureza, pero es el MENOS estable en area entre visitas (CV 16,3 % contra
12,8 % de la espectral). Ahora se sabe por que, y la causa esta en la
imagen, no en el metodo: la propia referencia de color -- que no depende
de ningun segmentador -- baja de **14,1 % de verde inequivoco en M1 a
11,8 % en M2 y 11,1 % en M3**. Es decir, en M2/M3 la foto RGB muestra
menos verde inequivoco, y ExG lo sigue fielmente (12,7 -> 9,5 -> 9,6 %)
mientras la espectral mantiene el area plana (12,8/13,4/13,2) rellenando
con lona en proporcion creciente. La estabilidad de la espectral es un
artefacto: es estable porque se contamina mas justo cuando ve menos hoja.
Esto explica la descomposicion de varianza que empeoraba en la cuarta
ronda (misiones 15,3 % -> 51,6 %): **no era un defecto de la via RGB, era
la confusion de iluminacion dejando de estar enmascarada.**

Detalle por planta del verde inequivoco: la caida M1->M3 se concentra en
las Nacional (`planta_01` 22,3->12,4; `planta_05` 18,2->12,4) mientras las
CCN51 quedan planas (`planta_06` 8,7/9,0/8,9; `planta_08` 8,3/8,6/9,1).
Anotado como observacion, sin interpretar: separar encuadre/distancia de
cambio real de la planta exige mirar las tomas, y esta ronda es solo de
mascaras.

**Limitacion propia de ExG, medida**: el 15-23 % de hoja inequivoca que no
captura NO es hoja en sombra sino hoja BRILLANTE -- V medio 145 en el
pixel perdido contra 119 en el capturado, y el 44 % pegado al contorno de
la mascara. Es reflejo especular: al ser espectralmente neutro sube R y B
y hunde (2G-R-B). Poco grave en la practica, porque el filtro especular
del pipeline descartaria esos pixeles de todas formas.

**Estado**: la eleccion de segmentador queda en ExG sobre RGB. NO se
recalculo ningun indice con la mascara nueva -- pedido explicito de
Victor, primero fijar la tecnica. La regla de "solo CSV y PNG, sin
documento de reporte" vuelve a regir mientras el analisis este reabierto.

**Figura adicional a pedido de Victor**: `14_exg_vs_sam2.py` genera
`fig_exg_vs_sam2.png`, comparando SOLO ExG y SAM2 (sin la espectral), porque
en `fig_mascaras_comparacion.png` el relleno solido azul de ExG se confundia
visualmente con la lona azul de fondo. Aqui cada mascara se dibuja como
CONTORNO (magenta ExG / amarillo SAM2) mas relleno tenue, visible sobre
cualquier fondo, y una columna de diferencia que resalta en naranja el hueco
que SAM2 rellena y ExG no. Promedio sobre las 24 tomas: SAM2 agrega 3.83% del
marco que ExG no cubre (huecos entre hojas); ExG agrega solo 0.06% que SAM2
no cubra -- confirma que SAM2 es superconjunto casi total de ExG, no un
metodo con informacion independiente.

### Sexta ronda: metodo de mascara configurable en el pipeline de produccion (2026-09-02)

Victor pidio dejar SAM2 (y ExG) disponibles como segmentador y "pulir" el
paso que calcula los indices, sin recalcular todavia -- eligio
explicitamente "ambos, configurable por parametro" cuando se le señalo que
pedir SAM2 a secas contradecia la recomendacion de la quinta ronda.

**Cambio**: `05_lote_indices.py` (`procesar_una_toma`, `procesar_lote`,
`graficar_boxplot_distribucion`) y `ejecutar_pipeline.py` ganan un parametro
`metodo_mascara` ("espectral" default / "exg" / "sam2"). Con el default sin
tocar, el comportamiento es BYTE-IDENTICO al de antes (verificado: mismos
`_px.npy`, misma mediana GNDVI, mismo cubo reusado sin reprocesar TIFF) --
nada de lo publicado se movio. Con "exg" o "sam2", el CSV y las figuras se
guardan con sufijo (`indices_maestro_exg.csv`, `serie_GNDVI_exg.png`, ...)
para que un lote de prueba nunca pise los resultados espectrales ya
entregados. El cubo de reflectancia (`_cubo.npy`) se reutiliza si ya existe
en vez de repetir preprocesamiento + co-registro -- no depende del metodo de
mascara, y para SAM2 evita rehacer lo mas lento del pipeline solo para
probar segmentacion.

**Limpieza de paso**: `12_evaluacion_mascaras.py` tenia su propio cacheo de
predictor SAM2 duplicado del de `11_mascara_rgb.py`. Se elimino la copia;
ahora `segmentar_rgb_sam2()` en 11 cachea el predictor a nivel de modulo
(antes lo reconstruia en cada llamada) y 12 lo reutiliza directamente.

**No se recalcularon los indices del estudio.** `indices_maestro.csv` y las
figuras publicadas siguen siendo las de la mascara espectral. Elegir "exg"
como tecnica definitiva (recomendado) o quedarse con "espectral" sigue
pendiente de decision de Victor -- este cambio solo deja el interruptor
listo para cuando se decida.

### Septima ronda: metricas estadisticas completas sobre la mascara ExG (2026-09-03)

Victor pidio fijar SAM2 como "tecnica de segmentacion regular" del framework
pero usar ExG para reducir ruido en ESTE calculo de metricas, implementar
ambos en todo el pipeline y, con el que dio mejor mascara, correr las
metricas estadisticas ya definidas (06 y 07) para decidir prioridades.

**Se corrieron las 24 tomas con los tres metodos** (`indices_maestro.csv`
ya existia; se generaron `indices_maestro_exg.csv` y
`indices_maestro_sam2.csv`, sufijo consistente con la sexta ronda). Los
tres coinciden en las conclusiones centrales del estudio:

| | espectral | exg | sam2 |
|---|---|---|---|
| r dosis-GNDVI (Nacional, n=5) | -0.200 | -0.181 | -0.181 |
| brecha Nacional - CCN51 | +0.0374 | +0.0361 | +0.0338 |
| planta con GNDVI mas bajo | planta_06 (control) | planta_06 (control) | planta_06 (control) |
| correlacion GNDVI vs espectral (24 tomas) | -- | r=0.818 | r=0.855 |

ExG y SAM2 correlacionan entre si a r=0.978 a nivel de mediana por toma
(coherente con IoU=0.737 espacial: discrepan en QUE pixeles exactos
incluyen, pero eso promedia parecido). **Se descarta correr las 24 tomas
completas de 06/07 tambien con SAM2**: dado que a nivel de mediana ya
coincide con ExG casi por completo, y que el defecto conocido de SAM2
(rellena huecos con maceta/tierra/sombra) degradaria la descomposicion de
varianza sin aportar informacion nueva, se prioriza el analisis profundo
sobre ExG -- que es el que gano la comparativa del script 12.

**06 y 07 quedan parametrizados** (`metodo_mascara` / argv, sufijo `_exg`
en todas las salidas) sin tocar ninguna de las cifras espectrales
publicadas. Resultado de correr el analisis completo sobre ExG
(`estadisticas_distribucion_exg.csv`, `metricas_completas_exg.csv`,
`correlacion_pixel_exg.csv`, figuras `est_*_exg.png`):

**Descomposicion de varianza -- se invierte respecto a la espectral**:

| | espectral | exg |
|---|---|---|
| GNDVI entre plantas | 70.1% | **41.5%** |
| GNDVI entre misiones | 15.3% | **51.6%** |
| GNDVI residual | 14.6% | 6.9% |
| ICC crudo | 0.592 | **0.172** |
| ICC sin efecto de mision | 0.769 | 0.811 |

Confirma con las 24 tomas completas (antes solo se habia visto en la
prueba parcial de la cuarta ronda) que **la mascara ExG resuelve el
Problema A pero destapa la confusion de iluminacion**: al quitar el sesgo
de que la contaminacion de lona crece con la mision (que en la mascara
espectral diluia artificialmente la varianza entre misiones), esa
varianza queda expuesta tal cual es. El ICC sin efecto de mision es
INCLUSO MEJOR con ExG (0.811 vs 0.769) -- la repetibilidad real, una vez
que se descuenta iluminacion, es igual de buena o mejor; lo que cambia es
cuanto de la varianza total hay que atribuirle a la mision para llegar
ahi.

**d de Cohen y Wasserstein contra controles -- el ranking no cambia**:

| planta | d (espectral) | d (exg) |
|---|---|---|
| planta_06 (control) | -0.183 | -0.204 |
| planta_07 | -0.052 | -0.053 |
| planta_08 | -0.046 | +0.042 |
| planta_03 | +0.047 | +0.085 |
| planta_01 (control) | +0.178 | +0.197 |
| planta_04 | +0.187 | +0.129 |
| planta_05 | +0.267 | +0.267 |
| planta_02 | +0.457 | **+0.508** |

`planta_02` sigue siendo la mas separada de los controles con ambas
mascaras (d "media" segun la convencion de Cohen, subiendo de 0.46 a
0.51), y `planta_06` sigue siendo el control con el GNDVI mas bajo de las
8 -- ninguna mascara cambia la conclusion de que no hay separacion
control-vs-tratada.

**Correlacion cruzada entre los 8 indices -- cambia de forma real, no solo
de numero**. A nivel de pixel (poblacion de pixeles no saturados en RE,
que sigue siendo la que manda aqui):

| | espectral | exg |
|---|---|---|
| GNDVI vs NDRE | 0.000 | **0.218** |
| GNDVI vs CI_RE | 0.007 | **0.113** |
| GNDVI vs MSR_RE | 0.002 | **0.158** |
| GNDVI vs CI_green | 0.796 | 0.620 |

La ortogonalidad casi perfecta entre familia verde y familia borde rojo
que se documento en la segunda ronda de metricas (R²≈0.00) NO es una
propiedad universal del dataset -- depende en parte de CUALES pixeles no
saturados selecciona la mascara. Con ExG, que no sesga hacia "los pixeles
mas brillantes" (la mascara espectral si lo hace via el filtro de sombra
atado al mismo criterio Otsu de vegetacion), sobrevive algo mas de señal
compartida entre familias (R² sube a 0.11-0.22) aunque siguen siendo,
sobre todo, mediciones distintas.

**I de Moran -- sin cambios de interpretacion**: GNDVI 0.80 (vs 0.80
espectral), NDVI 0.69 (vs 0.74), CI_RE 0.41 (vs 0.60, mas bajo -- coherente
con que ExG no filtra por saturacion de RE, asi que el patron espacial de
CI_RE hereda mas del ruido de saturacion).

**Conclusion de esta ronda**: la eleccion de mascara (espectral/ExG/SAM2)
NO cambia el veredicto del estudio -- las tres coinciden en que no hay
separacion control-vs-tratada ni relacion dosis-respuesta limpia, y en que
`planta_02` es la mas alta y `planta_06`/`07`/`08` las mas bajas. Lo que SI
cambia con la mascara es CUANTO de la varianza total hay que atribuirle a
iluminacion vs. planta -- y ExG, al eliminar la contaminacion de fondo,
hace ese numero mas honesto (51.6% mision) en vez de mas favorable
(15.3% con la espectral, inflado porque la contaminacion diluia la
varianza real entre misiones).

**Prioridad recomendada para continuar el estudio**, en base a esto:
1. Panel de calibracion radiometrica en campo -- ahora con MAS evidencia
   de que la confusion de iluminacion es el limite dominante, no un
   artefacto de la mascara.
2. Aumentar replicas por dosis (el numero de la ronda de estadisticas
   avanzadas sigue de pie: 27 plantas/grupo para el efecto de dosis
   observado, 4 para la brecha de variedad).
3. Decidir la mascara definitiva (ExG recomendado) es de MENOR prioridad
   de lo que parecia: no cambia ninguna conclusion del estudio, solo hace
   mas visible un problema que ya existia.

SAM2 queda fijado en el framework (`mr.segmentar_rgb_sam2()`,
`metodo_mascara="sam2"` en 05/07) como tecnica disponible, documentada,
para trabajos futuros que necesiten el objeto planta completo (area de
dosel, crecimiento) en vez de pixeles de hoja.

### Octava ronda: reorganizacion del framework + ExG fijado por defecto (2026-09-07)

Victor pidio ordenar todas las carpetas, dejar SAM2 como modelo por prompt
para uso futuro y ExG como el de este experimento, borrar lo que ya no
sirva, y dejar el framework listo para retomar el trabajo.

**`rutas.py` -- lo que faltaba estructuralmente.** Cada script construia sus
rutas a mano y repetia la logica del sufijo de metodo. Ahora hay una sola
fuente de verdad: `rutas.cubo()`, `rutas.px()`, `rutas.mapa()`,
`rutas.tabla()`, `rutas.figura()`, `rutas.segmentacion()`. El metodo de
mascara paso de sufijo a CARPETA, asi que los tres metodos tienen estructura
interna identica y comparar dos es comparar dos carpetas iguales. 546
archivos migrados, 0 sueltos. Los 12 scripts quedaron conectados a `rutas`.

**`METODO_POR_DEFECTO = "exg"`** en `rutas.py`. Los cuatro scripts que se
corren solos (`ejecutar_pipeline`, 06, 07, 08) aceptan el metodo como
argumento y usan ese default si no se pasa ninguno. SAM2 queda documentado
como el modelo por prompt para trabajo futuro (area de dosel, crecimiento),
con un aviso explicito en `procesar_lote()` si alguien lo elige para
calcular indices foliares.

**Limpieza**: se elimino `presentacion_directora_v2.pdf` (build del 14/8,
anterior a las correcciones del 18/8, nombre previo al renombrado -- estaba
huerfano desde entonces; se verifico que NO es un duplicado del PDF vigente
sino una version anterior). Se agruparon las 4 carpetas `Mision*/` en
`datos_crudos/` y los informes en `entregables/`, con el borrador v1 en
`entregables/historial/` (sigue sin editarse, como se pidio en su momento).
La raiz quedo en 6 carpetas + CLAUDE.md + README.md.

**`README.md` nuevo en la raiz**: mapa del framework -- como correr todo en
4 comandos, tabla de que hace cada script, la tabla de los tres metodos de
segmentacion, y las trampas conocidas (ruta hermana de `datos/`, scripts
numerados no importables, exiftool hardcodeado, cu128 para Blackwell).

**Bug propio, detectado al correr el pipeline completo**: al reemplazar las
rutas quedo `rutas.cubo(planta, visita)` con `planta`/`visita` sin definir
-- las 24 tomas fallaron con `name 'planta' is not defined`. Se corrigio y
se verifico corriendo la cadena completa de punta a punta. Tambien se
limpiaron docstrings que quedaron mintiendo (un parametro `csv_salida` que
ya no existe, y el aviso que llamaba a ExG "tecnica en evaluacion" cuando ya
es el metodo elegido).

**Verificacion**: `ejecutar_pipeline.py` + 07 + 06 + 08 corridos enteros con
ExG. Todos los numeros reproducen EXACTAMENTE los de la septima ronda
(R^2 0.402/0.218/0.113/0.620, Moran 0.803/0.693/0.414, ICC 0.172/0.811,
d de Cohen identicos) -- la reorganizacion no movio ningun resultado.

**Figura nueva**: `met_familias_indices.png` (script 08) -- dendrograma
sobre la distancia 1-R^2 mas la matriz reordenada por familia, con las cajas
dibujadas. Hace visible de un golpe que los 8 indices son ~4 mediciones.
Tambien se corrigio un numero escrito a mano en `met_correlacion.png` (decia
"867 mil pixeles pareados", el valor de la mascara espectral, en una figura
generada con ExG donde son 664 mil); ahora se lee del npz.

**Las 4 familias de indices** (enlace promedio sobre 1-R^2, nivel pixel,
mascara ExG):

| familia | indices | R^2 interno | que mide |
|---|---|---|---|
| borde rojo | NDRE, CI_RE, MSR_RE | 0.77-0.95 | absorcion en 730 nm |
| verde | GNDVI, CI_green | 0.62 | absorcion en 550 nm |
| rojo | NDVI, RE_R | 0.64 | absorcion en 650 nm |
| CVI | CVI | -- | no se agrupa con ninguna |

Entre familias el R^2 cae a 0.00-0.24. Confirma con la mascara limpia lo que
ya se sabia: **perder CI_RE por saturacion de RE costo un eje de informacion
independiente, no uno redundante.**

**Hallazgo nuevo, de la comparacion pixel vs toma**: dos pares se comportan
al REVES segun el nivel. GNDVI-CI_green da R^2=0.62 a nivel pixel pero 0.97
a nivel toma (discrepan sobre que pixel concreto es mas verde, pero ordenan
las 24 imagenes casi igual). NDVI-RE_R da 0.64 a nivel pixel y 0.00 a nivel
toma (coinciden dentro de una imagen y se contradicen entre imagenes). La
leccion practica: **elegir indice por su correlacion a nivel de pixel es un
error si lo que se va a comparar son tomas.** Para este estudio manda la
matriz de nivel toma.

**RESULTADO CLAVE de la octava ronda -- la incidencia NO sobrevive a la
mascara limpia.** En la segunda ronda de metricas, incidencia/severidad
daba r=+0.55 con la dosis (afectacion r=+0.62) y se marco como "hipotesis,
no hallazgo" por el IC ancho y la permutacion (p=0.267). Recalculado con la
mascara ExG, con el MISMO codigo, se derrumba:

| metrica vs dosis | mascara espectral | mascara ExG |
|---|---|---|
| incidencia | r=+0.661 (p=0.07) | **r=+0.024 (p=0.95)** |
| severidad | r=-0.122 (p=0.77) | r=-0.057 (p=0.89) |
| indice de afectacion | r=+0.542 (p=0.17) | **r=+0.125 (p=0.77)** |

La incidencia se mide como % de pixeles por debajo del p25 de los controles
de esa misma mision. La mascara espectral incorpora lona en una proporcion
que varia por planta Y crece con la mision (7.6 -> 15.6 %, quinta ronda), y
la lona tiene GNDVI distinto de la hoja: esos pixeles de fondo caian del
lado "afectado" del umbral. La correlacion que parecia prometedora era,
en buena parte, geometria de contaminacion de fondo.

La cautela de la segunda ronda estaba bien puesta y ahora tiene mecanismo
identificado, no solo un IC ancho. **Es el argumento practico mas fuerte de
por que la mascara importa**: las conclusiones de titular (r dosis-GNDVI,
brecha de variedad, ranking de plantas) NO cambian con la mascara, pero esta
metrica derivada si -- y era justo la que insinuaba una señal.

### Novena ronda: SAM2 con estadistica completa + auditoria del registro RGB->MS (2026-09-08)

Victor pidio (a) una guia de uso escrita, (b) correr las mismas metricas con
SAM2 que las que ya estaban con ExG, y (c) verificar y visualizar como se
transfiere la mascara del RGB al cubo multiespectral.

**`GUIA_DE_USO.md` nuevo en la raiz**: manual operativo -- requisitos con
versiones exactas, los 4 comandos en orden, tiempos por paso, donde queda
cada salida, como agregar una mision nueva, tabla de fallos comunes, y una
seccion de "que NO hacer".

**SAM2 con la cadena estadistica completa** (07 + 06 + 08). Los tres metodos
quedan ahora con el mismo juego de tablas y figuras. Comparacion:

| | espectral | exg | sam2 |
|---|---|---|---|
| GNDVI entre misiones | 15.3% | 51.6% | 42.3% |
| GNDVI entre plantas | **70.1%** | 41.5% | 51.7% |
| GNDVI residual | 14.6% | 6.9% | **6.1%** |
| SD residual | 0.0128 | 0.0116 | **0.0094** |
| ICC crudo | 0.592 | 0.172 | 0.325 |
| ICC sin efecto de mision | 0.769 | 0.811 | **0.860** |
| d de Cohen planta_02 | +0.457 | +0.508 | +0.427 |
| MDE con n=2 | 0.069 | 0.062 | **0.050** |

SAM2 queda en medio de los otros dos en casi todo. Su SD residual es la mas
baja (0.0094) y su ICC descontando mision la mas alta (0.860), lo que tiene
una explicacion mecanica sencilla y NO significa que mida mejor: al rellenar
los huecos entre hojas promedia sobre mas pixeles y sobre una region de
forma mas estable entre visitas, asi que suaviza. Es menos ruido a costa de
promediar pixeles que no son hoja -- el mismo 3.8% de fondo incorporado que
ya estaba medido. **Menor varianza no es mejor medicion si parte de lo que
se promedia no es el objeto de estudio.**

**La incidencia confirma el patron de la octava ronda**: r con la dosis
+0.661 (espectral) -> +0.291 (sam2) -> +0.024 (exg). Ordena exactamente
igual que la contaminacion de fondo de cada mascara (11.2% / 3.8% / 0.01%).
Es la evidencia mas directa de que aquella correlacion venia del fondo.

**AUDITORIA DEL REGISTRO -- lo mas importante de esta ronda.**
`15_transferencia_mascara.py` nuevo: visualiza el recorrido completo
(mascara sobre el RGB nativo con el marco MS proyectado -> cubo MS ->
mascara transferida -> zoom al borde) y audita las 24 tomas.

Se corrigio un malentendido conceptual que estaba implicito: **la
transferencia NO es un desplazamiento de pixeles que compense la separacion
entre lentes.** Es una homografia completa estimada por imagen. Descompuesta:

| componente | rango medido |
|---|---|
| escala | 1.52 - 2.05 (el DOMINANTE) |
| rotacion | -2.8 a +2.5 grados |
| traslacion | 129 - 500 px |
| perspectiva | ~2e-5 |

El componente dominante es la ESCALA, no la traslacion, porque los sensores
no estan solo desplazados: tienen campos de vision distintos (el marco MS
cubre ~84% del ancho del RGB). Un shift puro no podria alinearlos nunca.

**Hallazgo nuevo, medido, que no estaba documentado**: hay un desplazamiento
residual SISTEMATICO de la mascara transferida respecto a la hoja real del
cubo MS. Medido corriendo la mascara en un barrido +-40 px y buscando la
IoU maxima contra una referencia de hoja derivada del propio NIR (Otsu):

| mision | inliers | desplazamiento residual | direccion |
|---|---|---|---|
| M1 | 122 | **27.8 px** | (-17, -21) |
| M2 | 47 | 20.6 px | (-16, -10) |
| M3 | 295 | **12.6 px** | (-5, -7) |

La direccion es consistente en casi todas las tomas (dx y dy negativos), o
sea que **es paralaje, no ruido**: la homografia se ajusta al plano donde
cayeron los puntos SIFT (sobre todo la lona, que tiene mas textura) y las
hojas, 10-30 cm mas cerca de la camara, quedan corridas. Mas inliers = mejor
ajuste: la Mision 3 (295 inliers) es la mejor alineada, la Mision 1 la peor.
Nota: una lectura VISUAL de la figura sugeria lo contrario -- la medicion lo
desmintio.

La erosion de 7 px que aplica `mascara_desde_rgb()` **no absorbe** un
residuo de 12-28 px, contra lo que se suponia.

**Pero el impacto en los resultados es despreciable**, y esto tambien se
midio en vez de suponerlo: recalculando GNDVI con la mascara corregida por
ese desplazamiento, toma por toma, el cambio medio de la mediana es +0.0006
(maximo 0.0106), r=0.9946 entre ambas versiones, y las conclusiones no se
mueven (r dosis-GNDVI -0.167 -> -0.171; brecha de variedad +0.0293 ->
+0.0321; planta_06 sigue siendo la mas baja). La razon: el desplazamiento
mueve el BORDE de la mascara, pero el interior -- que es donde vive la gran
mayoria de los pixeles -- sigue cayendo sobre hoja.

Queda documentado como limitacion conocida y cuantificada. Si algun dia
importa la precision de borde (area foliar, mapas por hoja), la correccion
ya esta medida por toma en
`salidas/segmentacion/tablas/alineacion_mascara.csv` y aplicarla es un
`np.roll`. Para promediar indices no hace falta.

### Decima ronda: auditoria de la mascara final + figuras huerfanas (2026-09-08)

Victor reviso `fig_transferencia_mascara.png` y observo que en el zoom de
`planta_03` los contornos no caian sobre las hojas blancas del NIR, con
mucho fondo negro dentro. Pidio (a) revisar si hay que mejorar los bordes o
segmentar directamente las MS, (b) ver las 24 mascaras, y (c) auditar todas
las figuras del framework.

**DEFECTO EN MI PROPIA FIGURA, no en el pipeline.** El script 15 dibujaba la
mascara CRUDA -- solo la transferencia geometrica -- sin los filtros de
erosion (7 px), sombra (percentil 15 de NIR) y especular que `mascara_desde_
rgb()` aplica DESPUES y que son los que realmente definen lo que entra al
calculo de indices. Victor estaba juzgando un paso intermedio. Medido sobre
las 24 tomas:

| | mascara CRUDA | mascara de PRODUCCION |
|---|---|---|
| no-hoja dentro (Otsu sobre NIR) | 14.6 % | **0.7 %** |
| lona dentro (referencia HSV) | 2.6 % | **0.00 %** |
| tomas con 0.0 % de no-hoja | 0 de 24 | **18 de 24** |

El filtro de sombra elimina exactamente los pixeles oscuros que el
desalineamiento residual (novena ronda) arrastra. **Los dos hallazgos
encajan**: hay 12-28 px de desplazamiento real, y el filtro de sombra los
absorbe donde importa. Script 15 corregido para dibujar la de produccion, y
figura nueva `fig_cruda_vs_produccion.png` que contrasta las dos
explicitamente para que el malentendido no se repita.

**EL BALANCE HONESTO, medido contra la referencia de color validada** (no
contra NIR, ver abajo): los filtros conservan el **73 %** de la mascara
transferida, la mascara final recobra el **63 %** del verde inequivoco y
mete **0.00 %** de lona. O sea: la mascara es CONSERVADORA -- no contamina,
pero deja fuera ~37 % de hoja real. Reconcilia con la quinta ronda:
0.848 (recobrado de ExG) x 0.73 (lo que conservan los filtros) = 0.62.
El sesgo es hacia hoja BRILLANTE, porque el filtro de sombra quita el
percentil 15 mas oscuro -- que es el mismo mecanismo ya documentado como
causa del sesgo de saturacion de RE (Problema B). No es un defecto nuevo,
es el mismo compromiso, ahora cuantificado.

**ERROR PROPIO EN LA REFERENCIA, detectado y corregido a mitad del
analisis.** Primero medi el recobrado contra "NIR > Otsu" y salio 47.9 %,
con Mision 1 en 29.2 %. Antes de reportarlo verifique la referencia: en la
Mision 1 ese umbral clasifica como hoja el **37-56 % del encuadre** cuando
el verde real es 8-18 % (razon 2.5x a 5.6x) -- estaba metiendo lona, porque
con luz difusa la lona tambien es brillante en NIR y el histograma no queda
bimodal. En M2/M3 la razon es ~1.0. La referencia valida es la HSV de la
quinta ronda; con ella el recobrado es 63 %, no 48 %. **Queda anotado en el
docstring de `auditar_las_24()` para que nadie repita el atajo.**

**SEGMENTAR LAS MS DIRECTAMENTE: PROBADO Y DESCARTADO.** En la tercera ronda
solo se pudo probar GrabCut (torch no estaba instalado). Ahora se probo SAM2
sobre el falso color NIR-RE-R construido desde el cubo, con caja central:

| toma | score | % encuadre | lona dentro | IoU vs produccion |
|---|---|---|---|---|
| planta_03 M1 | 0.902 | 18.9 % | 9.2 % | 0.545 |
| planta_03 M2 | 0.409 | 39.9 % | **54.5 %** | 0.185 |
| planta_03 M3 | 0.900 | 17.0 % | 21.1 % | 0.376 |
| planta_08 M3 | 0.609 | 53.4 % | **78.9 %** | 0.106 |

En la mitad de los casos segmenta la LONA, no la planta. Confirma con un
modelo moderno lo que la tercera ronda concluyo con GrabCut: **el problema
no es el algoritmo, es el contraste de la imagen de entrada.** Dato util:
el propio score de SAM2 delata los fallos (0.41 y 0.61 contra 0.90 en los
que funcionan), asi que serviria como filtro automatico si alguien
insistiera por esta via. **La ruta RGB no es una preferencia, es una
necesidad.**

**Auditoria de figuras.** Se mapeo cada PNG al script que lo genera. Dos
huerfanas reales, ambas del 2026-08-31, generadas por scripts de scratchpad
que ya no existen: `met_comparacion_mascaras.png` y
`met_mascara_rgb_vs_espectral.png`. **Eliminadas.** El resto que un grep
literal marcaba como huerfano son falsos positivos: se generan con f-strings
(`f"serie_{indice}"`, `f"fig_todas_mascaras_{metodo}"`, `f"{nombre}_grid"`).
`09_segmentacion.py` no genera ninguna figura, solo su CSV.

**Tambien se detectaron 4 CSV no reproducibles** que yo mismo habia generado
con scripts sueltos durante el diagnostico (`alineacion_mascara.csv`,
`balance_mascara_produccion.csv`, `contaminacion_no_hoja.csv`,
`recobrado_hoja.csv`). Se consolidaron dentro de `auditar_las_24()` en el
script 15 -- que ahora emite todas esas columnas en `calidad_registro.csv` --
y se borraron. Regla que queda: **todo archivo en `salidas/` tiene que ser
regenerable por un script del framework.**

**Figura nueva**: `fig_todas_mascaras_exg.png` -- las 24 mascaras de
produccion sobre NIR, con % de encuadre, % de no-hoja e inliers por toma.
Es la lamina para revision visual completa que faltaba.

### Undecima ronda: subir el recobrado de la mascara sin meter fondo (2026-09-08)

Victor pregunto si el 63 % de recobrado se podia mejorar para tomar hojas
completas. Se descompuso primero la perdida, paso a paso, contra el verde
inequivoco del RGB:

| paso | recobrado | cuesta |
|---|---|---|
| ExG transferida al marco MS | 84.8 % | (15.2 pts que ExG no capta) |
| + erosion 7 px | 74.1 % | **-10.7 pts** |
| + filtro de sombra, percentil fijo p15 | 63.0 % | **-11.0 pts** |
| + filtro especular p99.5 | 62.7 % | -0.3 pts |

Tres perdidas casi iguales. Se probaron cinco variantes midiendo SIEMPRE
las dos cosas a la vez -- recobrado Y lona incorporada -- porque subir una
a costa de la otra no es mejora:

| variante | recobrado | lona | veredicto |
|---|---|---|---|
| base (actual) | 62.72 % | 0.00 % | referencia |
| A: corregir shift medido + erosion 3 px | 62.76 % | **4.95 %** | **RECHAZADA** |
| B: sombra adaptativa (mediana-2.5*MAD) | 66.41 % | 0.00 % | adoptada |
| C: rellenar huecos por area (<=2000 px) | 70.18 % | 0.138 % | superada por G |
| D: A+B+C | 72.79 % | 5.26 % | rechazada (arrastra A) |
| **G: rellenar huecos filtrando por COLOR** | **71.05 %** | **0.006 %** | **adoptada** |

**A es el resultado negativo mas util de la ronda.** La novena ronda midio
un desplazamiento residual sistematico de 12-28 px y quedo la idea de
corregirlo y bajar la erosion. Se probo: no gana NADA de recobrado (+0.04
pts) y mete 4.95 % de lona. La erosion de 7 px no es un margen conservador
de mas -- es lo que sostiene el 0 % de contaminacion. **Queda cerrada esa
via**, con numeros.

**Por que rellenar huecos POR COLOR y no por area.** Hay dos tipos de hueco
encerrado por la mascara ExG y solo uno es hoja: vena / reflejo / sombra
propia (es hoja) contra claro entre dos hojas cruzadas (es LONA). Un umbral
de area no los separa -- hay claros de lona pequenos y venas grandes. El
color si: se rellena el hueco solo si menos del 2 % de sus pixeles es azul
de lona. Contra el corte por area equivalente gana en las DOS columnas
(71.05 % vs 70.18 % de recobrado, 0.006 % vs 0.138 % de lona), no es un
intercambio.

**NO es lo que hace SAM2.** SAM2 rellena todo el interior del objeto planta,
claros de lona incluidos (3.8 % de fondo). Aqui cada hueco se juzga por
separado y el que es lona se deja fuera.

**Implementado** en `11_mascara_rgb.py`: funciones nuevas
`rellenar_huecos_foliares()` y `filtro_sombra_adaptativo()`, activadas por
defecto en `mascara_desde_rgb(rellenar_huecos=True, sombra_adaptativa=True)`.
El comportamiento anterior se reproduce EXACTO pasando ambos en False
(verificado: planta_03/M2 da 377,367 px, identico al historico).

**Resultado sobre las 24 tomas, recalculado entero**: recobrado
62.7 % -> 71.1 %, lona 0.00 % -> 0.006 % (maximo 0.02 %), y **+13.3 % de
pixeles de hoja** (9,479,072 -> 10,739,864).

**Las conclusiones del estudio NO cambian**, una vez mas:

| | antes | con mascara mejorada |
|---|---|---|
| r dosis-GNDVI (Nacional) | -0.181 | -0.169 |
| brecha Nacional - CCN51 | +0.0361 | +0.0347 |
| planta mas baja / mas alta | planta_06 / planta_02 | planta_06 / planta_02 |
| d de Cohen planta_02 | +0.508 | +0.492 |
| ICC sin efecto de mision | 0.811 | 0.810 |
| GNDVI entre plantas | 41.5 % | 42.5 % |

Efecto secundario notable: el SD residual baja de 0.0116 a 0.0114 y CI_RE
mejora bastante su residual (18.9 % -> 11.8 %), aunque su componente de
mision sube a 82.3 % -- coherente con que ahora entran mas pixeles de vena
y sombra interna, que son justo los que NO saturan en RE.

**Correccion en mi propia figura**: `fig_todas_mascaras_exg.png` reportaba
"no-hoja" con Otsu sobre NIR, metrica que la decima ronda ya habia
mostrado poco fiable, y que ademas ahora cuenta como error las venas y
sombras internas recien recuperadas (que si son hoja). Cambiada a la
referencia HSV validada: ahora muestra `lona` (fondo incorporado) y
`recobra` (% del verde inequivoco) por toma.

### Duodecima ronda: el NIR aporta lo que el RGB no puede ver (2026-09-09)

Victor pregunto (a) como se estaba verificando el salto 62.7 % -> 71.1 %,
(b) si la blancura de la hoja en las MS permitiria subir mas, y (c) como se
ven las mascaras en las OTRAS bandas, porque solo se habian mostrado sobre
NIR. Las tres preguntas dieron resultado.

**(a) LIMITACION DECLARADA de la medicion de recobrado.** La mascara sale de
ExG sobre el RGB y la referencia es HSV sobre el MISMO RGB. Medido: IoU 0.838
entre ambas, 98.6 % de ExG cae dentro del verde de referencia. No son la
misma regla -- si lo fueran daria IoU~1.0 -- pero **comparten el sesgo de
mirar solo color visible: la referencia NO puede detectar hoja que el RGB no
ve como verde.** Todo el recobrado reportado hasta la undecima ronda estaba
medido contra un techo incompleto.

**(b) EL NIR SI APORTA, y era el hueco de toda la via RGB.** La vegetacion
es muy reflectiva en 860 nm independientemente de como se vea en verde, asi
que ve hoja en sombra propia, hoja oscura y borde de dosel que el RGB no
llama verde. Nuevo `crecer_por_nir()` en `11_mascara_rgb.py`: crecimiento
REGIONAL (solo desde hoja ya confirmada) hacia vecinos brillantes en NIR.

Se llego por eliminacion, midiendo cada intento:

| variante | recobrado | lona | maceta | veredicto |
|---|---|---|---|---|
| base (undecima ronda) | 71.08 % | 0.006 % | 0.663 % | referencia |
| NIR sin veto | 83.12 % | **6.94 %** | -- | RECHAZADA: 25 % de lo agregado es lona |
| NIR + veto lona | 83.09 % | 0.005 % | **2.95 %** | mejor, pero se come la maceta |
| **NIR + veto lona Y maceta** | **83.05 %** | **0.005 %** | **0.550 %** | **adoptada** |

Los dos vetos hacen falta: la lona azul tambien es brillante en NIR (por eso
un Otsu global sobre NIR marca 37-56 % del encuadre en la Mision 1), y con
el veto de lona sola la maceta se cuela (12 % de lo agregado). Con los dos,
**sube el recobrado y BAJA el fondo a la vez** -- no es un intercambio.

**Bug propio en la primera prueba**: el crecimiento estaba escrito como
`nuevo = dilate(out) & cand`, que puede QUITAR pixeles de `out` si no
cumplen `cand`. Por eso k=1.5 daba menos recobrado que la base (69.98 vs
71.08), un resultado imposible que delato el error. Correcto:
`nuevo = out | (dilate(out) & cand)`.

**ORDEN, que tambien estaba mal en la primera prueba**: hay que crecer ANTES
del filtro de sombra, no despues. Creciendo despues se devuelven pixeles que
el filtro ya habia descartado por oscuros, lo que vacia de sentido al filtro.
Con el orden correcto (buscar toda la hoja, luego descartar la
radiometricamente inservible) k=4.5 da 85.5 % en vez del 89.2 % aparente.

**Resultado final sobre las 24 tomas**:

| | undecima ronda | con crecimiento NIR |
|---|---|---|
| recobrado del verde inequivoco | 71.1 % | **85.5 %** |
| fondo (lona+maceta) en la mascara | 0.669 % | **0.540 %** |
| pureza | 98.8 % | 95.3 % |
| pixeles de hoja, 24 tomas | 10,739,864 | **13,406,504** |

Los 3.5 puntos de pureza que se pierden NO son fondo: son pixeles que no son
verde inequivoco NI lona NI maceta -- hoja oscura y borde de hoja, que es
exactamente lo que este paso busca. Acumulado desde la decima ronda:
recobrado 62.7 % -> 85.5 %, pixeles +41 %.

**Y la estadistica MEJORA, que es la comprobacion que importa**:

| | decima ronda | undecima | con NIR |
|---|---|---|---|
| GNDVI entre plantas | 41.5 % | 42.5 % | **49.3 %** |
| GNDVI entre misiones | 51.6 % | 50.5 % | **45.0 %** |
| GNDVI residual | 6.9 % | 7.0 % | **5.7 %** |
| SD residual | 0.0116 | 0.0114 | **0.0092** |
| ICC crudo | 0.172 | 0.187 | **0.289** |
| ICC sin efecto de mision | 0.811 | 0.810 | **0.861** |
| MDE con n=2 | 0.062 | 0.061 | **0.050** |

Sube el componente que interesa (entre plantas), baja el de iluminacion y
baja el ruido. Tiene mecanismo: promediar sobre mas hoja -- incluida la
sombreada -- da una muestra mas representativa de la planta y reduce el
sesgo hacia pixeles brillantes que estaba documentado desde el Problema B.

**Conclusiones del estudio, otra vez sin moverse**: brecha de variedad
+0.0345 (antes +0.0347), planta_06 la mas baja, planta_02 la mas alta. La
r dosis-GNDVI pasa de -0.169 a -0.114 -- se debilita, pero nunca fue
distinguible de ruido (IC95% [-0.92, +0.83] con n=5).

**(c) LA MASCARA EN LAS CUATRO BANDAS.** Figura nueva
`fig_mascara_todas_bandas.png`: la misma mascara sobre G, R, RE y NIR. Es
una comprobacion real, no cosmetica -- las bandas se co-registran entre si
con ECC en el script 01 y ese registro salio flojo para G y R (0.34-0.43).
Verificado: la mascara cae sobre las mismas hojas en las cuatro, sin
desplazamiento visible, y el contraste dentro/fuera es estrecho y
consistente en las 24 tomas.

**PREDICCION PROPIA EQUIVOCADA, corregida en el codigo.** Escribi en el
docstring que el contraste en R deberia ser NEGATIVO (la clorofila absorbe
rojo, la hoja deberia verse oscura). Medido, sale POSITIVO en las cuatro
bandas. La razon: **la lona es AZUL y el sensor MS no tiene banda azul**
(G, R, RE, NIR), asi que la lona tiene reflectancia bajisima en las cuatro
-- lo que ya estaba documentado (~0.0003-0.002, cerca del piso de ruido).
La hoja es mas brillante que la lona en todas.

Lo que si confirma la fisica es el ORDEN:

| banda | contraste | lectura |
|---|---|---|
| RE | +0.701 | la hoja dispara en el borde rojo; ademas es la banda con mas ganancia |
| NIR | +0.435 | la estructura celular refleja fuerte |
| G | +0.381 | |
| R | **+0.156** | EL MAS DEBIL: la clorofila absorbe rojo, la hoja tambien es oscura ahi y los efectos casi se cancelan |

Que R sea el mas debil de los cuatro ES la firma de la clorofila; se
manifiesta como contraste menor, no como signo negativo. Docstring y titulo
de la figura corregidos para no dejar la afirmacion falsa en el codigo.
Tabla nueva: `contraste_por_banda.csv`.

### Decimotercera ronda: figuras reorganizadas por planta y puestas al dia (2026-09-09)

Victor detecto que varias figuras estaban obsoletas y pidio reorganizarlas.
Tenia razon: **las figuras de los scripts 12/13/14 leian el cache npz del
2026-08-31** y por tanto seguian mostrando el metodo ExG anterior al relleno
de huecos (11a ronda) y al crecimiento por NIR (12a). Y
`fig_transferencia_mascara.png` era del 08-09, anterior al cambio del 09-09.

**CAMBIO DE CRITERIO en el script 12.** Antes solo evaluaba mascaras CRUDAS
(segmentador aislado, filtros desactivados) -- correcto para ELEGIR
segmentador, pero ya no describe el metodo: el relleno de huecos y el
crecimiento NIR son parte de ExG, no filtros de usabilidad. Ahora guarda y
mide los DOS juegos, `etapa` = "cruda" o "produccion", y las figuras usan
produccion. Comparacion con las 24 tomas:

| metodo | etapa | % encuadre | lona | pureza | recobrado |
|---|---|---|---|---|---|
| espectral | cruda | 13.14 | 11.17 | 75.57 | 81.00 |
| exg | cruda | 10.59 | 0.01 | 98.78 | 84.83 |
| sam2 | cruda | 14.36 | 3.84 | 85.46 | 98.81 |
| espectral | **produccion** | 10.48 | **9.61** | 83.96 | 71.54 |
| **exg** | **produccion** | 11.09 | **0.00** | 95.30 | **85.46** |
| sam2 | **produccion** | 12.35 | 2.09 | 89.89 | 89.38 |

**ExG y SAM2 casi convergen en produccion**: IoU 0.902 (era 0.737 en crudas),
y ExG solo aporta 0.003 % que SAM2 no tenga. Con el crecimiento NIR, ExG
alcanza a SAM2 en cobertura SIN su 2.09 % de fondo. El argumento a favor de
ExG es ahora mas fuerte que cuando se eligio.

**Figuras reorganizadas POR PLANTA.** Con 24 tomas en una lamina cada panel
queda demasiado chico para juzgar un borde de hoja, que es justo lo que hay
que poder ver:

    fig_comparacion_<planta>.png   3 misiones x [color real, espectral, ExG,
                                   SAM2, discrepancia] -- 8 archivos
    fig_bandas_<planta>.png        3 misiones x [RGB registrado, G, R, RE,
                                   NIR] -- 8 archivos, con metricas completas
                                   por panel

**ELIMINADAS**, con su codigo, no solo el archivo:
- `fig_mascaras_zoom.png` -- ya cumplio su papel (probar la contaminacion de
  la mascara espectral en el peor caso).
- `fig_mascaras_contacto.png` -- las 24 en pequeno, superada por las de por
  planta.
- `fig_todas_mascaras_exg.png` -- la banda NIR ya esta en `fig_bandas_*`.
- `fig_mascara_todas_bandas.png` -- reemplazada por las 8 por planta.

**Paleta corregida**: el relleno de ExG era AZUL (#2a78d6) y se confundia con
la lona azul de fondo -- el mismo error que Victor ya habia señalado en la
5a ronda para otra figura. Ahora magenta / amarillo / rojo-naranja: ninguna
azul (color de la lona), ninguna verde (color de la hoja). Tambien se
corrigio el encabalgamiento de los titulos de 3 lineas sobre la fila de
arriba (`h_pad=3.2`).

**Rotulo corregido en `fig_transferencia_mascara.png`**: el panel ③ decia
"mascara transferida al marco MS" cuando dibuja la de PRODUCCION. Etiquetar
mal ese panel fue exactamente lo que llevo al diagnostico equivocado de la
10a ronda. Ahora dice "mascara FINAL de produccion" y enumera los pasos.

**Lo que `fig_bandas_<planta>.png` hace visible por primera vez**: la
saturacion de RE DENTRO de la mascara, por toma. En `planta_03`:
22.5 % (M1) -> 84.3 % (M2) -> 96.4 % (M3), con G/R/NIR en ~0 %. Es el
Problema B, que estaba documentado como numero en el CSV, ahora visible
banda por banda junto a la mascara.

### Decimocuarta ronda: SAM2 igualado, informe de metricas y literatura (2026-09-09)

Victor pidio (a) igualar la metodologia con SAM2 para poder compararla y
separar las figuras de segmentacion por metodo, (b) un informe explicativo a
detalle de como se calcula cada metrica y que dio, y (c) revisar como se
asocia lo obtenido con estudios previos de indices de vegetacion en cacao y
clorofila.

**SAM2 igualado sin tocar codigo de segmentacion.** `mascara_desde_rgb()`
aplica el relleno de huecos, el crecimiento por NIR y la sombra adaptativa
**independientemente del metodo**, asi que SAM2 ya heredaba la metodologia de
la 11a y 12a ronda -- lo unico que faltaba era volver a correrlo (sus tablas
eran del 2026-09-03). Corrida la cadena entera (`ejecutar_pipeline` + 07 + 06
+ 08 con `sam2`).

**Separacion por metodo, extendida a las TABLAS.** Las figuras del script 15
ya iban a `figuras/<metodo>/`. Se detecto que sus dos CSV
(`calidad_registro.csv`, `contraste_por_banda.csv`) **compartian ruta**:
correr el script con `sam2` sobreescribia en silencio los de `exg`. Ahora van
a `tablas/<metodo>/`. Los 10 juegos de figuras existen para ambos metodos.

**Tabla maestra con los tres metodos y metodologia igualada:**

| | espectral | exg | sam2 |
|---|---|---|---|
| lona incorporada (produccion) | 9.61 % | **0.005 %** | 2.09 % |
| recobrado del verde | 71.5 % | 85.5 % | **89.4 %** |
| pixeles de hoja (24 tomas) | 12,676,898 | 13,400,888 | 14,932,018 |
| GNDVI entre misiones | 15.3 % | 45.0 % | 40.3 % |
| GNDVI entre plantas | 70.1 %* | 49.3 % | 53.0 % |
| GNDVI residual | 14.6 % | **5.7 %** | 6.7 % |
| SD residual | 0.0128 | **0.0092** | 0.0094 |
| ICC crudo | 0.592* | 0.289 | 0.344 |
| ICC sin mision | 0.769 | **0.861** | 0.851 |
| MDE con n=2 | 0.069 | **0.050** | 0.051 |
| r dosis-GNDVI (Nacional) | -0.200 | -0.114 | -0.167 |
| brecha de variedad | +0.0374 | +0.0345 | +0.0333 |
| d de Cohen planta_02 | +0.458 | +0.443 | +0.411 |

(*) infladas por la contaminacion de fondo creciente con la mision.

**IoU exg-sam2 en produccion: 0.902** (crudas 0.737). Con el crecimiento NIR,
ExG alcanza a SAM2 en cobertura sin su 2.09 % de fondo. Se mantiene ExG como
metodo de este experimento.

**Bug de reproducibilidad corregido en el script 12**: `iou_cruzada()` solo
calculaba las mascaras CRUDAS, asi que el 0.902 de produccion se venia
citando de memoria sin que ningun script lo emitiera. Ahora devuelve las dos
etapas en formato largo (`etapa, metodo_a, metodo_b, iou`) y
`iou_cruzada.csv` las contiene. Cumple la regla de la 10a ronda: todo archivo
de `salidas/` regenerable por un script del framework.

**CORRECCION IMPORTANTE -- la incidencia NO se derrumbaba.** En la octava
ronda quedo anotado que la correlacion incidencia-dosis caia de r=+0.66
(espectral) a **r=+0.024** con la mascara ExG, y se concluyo que la señal era
geometria de contaminacion de fondo. **Recalculado con la mascara ExG
vigente, sube en vez de caer.** Sobre GNDVI, Nacional n=5, con permutacion
exacta de las 120 asignaciones posibles de dosis:

| mascara | incidencia | indice de afectacion | perm. p | IC 95 % |
|---|---|---|---|---|
| espectral | +0.550 | +0.617 | 0.267 | [-0.58, +0.97] |
| **exg (actual)** | +0.618 | **+0.763** | **0.150** | [-0.37, +0.98] |
| sam2 | +0.633 | +0.623 | 0.258 | [-0.58, +0.97] |

Dos causas de la discrepancia, ambas mias: (1) el numero de la 8a ronda se
calculo sobre la mascara ExG de ese momento, que recobraba 62.7 % del verde
contra 85.5 % de la actual -- el relleno de huecos y el crecimiento NIR la
cambiaron bastante; (2) al recalcular ahora, la primera pasada promedio sobre
los TRES indices del CSV en vez de filtrar a GNDVI, lo que daba +0.379/+0.285
y parecia confirmar el derrumbe. Se detecto al no reproducir el p=0.267
historico; con el filtro correcto reproduce exacto.

**Sigue sin ser un hallazgo**, y ahora con cuatro razones medidas:
permutacion exacta p=0.150; IC que incluye el cero; **cae de +0.763 a +0.339
al quitar solo `planta_05`** (la dosis mas alta); y multiplicidad (>=6
metricas contra los mismos 5 puntos). Pero la conclusion correcta ya no es
"era contaminacion de fondo" sino **"es inestable"**: se movio
+0.617 -> +0.125 -> +0.763 en tres versiones de mascara mientras las
conclusiones de titular se movieron menos de 0.01. Queda como HIPOTESIS
ABIERTA a medir con replicas, no a re-analizar con estos 5 puntos.

**Resultado nuevo que SI se cae: la asimetria.** Estaba documentado como
"hallazgo lateral que apoya la tesis de iluminacion" -- la asimetria de la
distribucion de pixeles cambiaba de signo entre M1 (+0.20) y M2/M3 (-0.27,
-0.19) en las 8 plantas a la vez. Con la mascara limpia es **negativa en las
tres misiones** (exg -0.229/-0.250/-0.207; sam2 -0.296/-0.325/-0.313). El
cambio de signo era lona, no forma de la distribucion de la hoja. NO cambia
el veredicto sobre iluminacion: el salto de GNDVI M1->M2 sigue ahi y es MAS
grande con la mascara limpia (+0.044 con ExG contra +0.025 con la espectral).

**`INFORME_METRICAS.md` nuevo en la raiz** -- documento de trabajo interno
para Victor (no entregable; el de la directora sigue intacto). Siete
secciones: mapa peticion->metrica->script, la cadena de pixel a numero, las
12 metricas una por una (que pregunta responde / formula / como se lee / que
dio / donde falla), la tabla maestra de los tres metodos, que resiste el
cambio de mascara y que no, la conexion con la literatura, y donde vive cada
archivo.

**Revision de literatura (con busqueda web, no de memoria).** Siete
conexiones; cuatro sostienen decisiones ya tomadas y una reencuadra el
resultado nulo:

1. **GNDVI**: Gitelson, Kaufman y Merzlyak (1996), *Remote Sensing of
   Environment* 58(3):289-298 lo proponen justamente por su mayor rango
   dinamico y sensibilidad a clorofila frente a NDVI. Trabajo reciente con
   UAV multiespectral lo reporta como el mas correlacionado con clorofila
   (r=0.82). Coincide con la eleccion hecha aqui, aunque por otra via
   (estabilidad: varianza, Moran y outliers, tres rankings independientes).
2. **Techo de NDVI**: la saturacion en doseles densos esta bien documentada
   (la banda roja se satura por absorcion de clorofila mientras la NIR sigue
   creciendo por dispersion multiple). El 0.71-0.78 observado no es un fallo
   de calculo.
3. **CI_RE**: los indices de borde rojo vienen de Gitelson y Merzlyak (1996,
   ~700 nm, r^2>0.95 contra clorofila) y la literatura los reporta entre los
   mas precisos. **Que aqui sean los peores no contradice eso: la banda RE
   del M3M esta en 730 nm, ya en el hombro NIR**, y la camara le da la
   ganancia mas alta de las cuatro -> satura en 61-98 % de los pixeles de
   hoja. No es el indice, es este sensor a esta distancia.
4. **Cadmio en cacao -- lo que reencuadra el resultado nulo**: Fernandez-Paz
   et al. (2021, *Frontiers in Plant Science*) usan 0.43 vs **7.49 mg/kg** en
   suelo con **4 replicas x 10 plantas** y si ven efecto (fotosintesis -40 %
   en PA121). *S. Afr. J. Bot.* (2025) ve efecto en dos poblaciones hibridas
   bajo condiciones controladas. **Aqui: 0-3 ug/L y UNA planta por dosis.**
   La literatura no contradice este diseño, lo dimensiona -- coincide con el
   calculo de potencia propio (~15 plantas/grupo). Ademas hay reportes de
   **efecto NO monotono a dosis bajas** (en lechuga, 1 y 5 mg/kg *suben* la
   clorofila relativa y solo 10-20 mg/kg la bajan), lo que hace menos anomalo
   que `planta_02` (segunda dosis mas baja) tenga el GNDVI mas alto.
5. **La coincidencia mas fuerte con lo publicado no era la buscada**:
   Fernandez-Paz encuentra que el GENOTIPO modula la respuesta al Cd
   (h^2=0.19 para clorofila) y el estudio de 2025 que una poblacion hibrida
   mantiene mas clorofila que la otra bajo el mismo Cd. Aqui la VARIEDAD
   (Nacional vs CCN51, +0.0345) separa mas que la dosis. Es el hallazgo de
   este dataset que mejor encaja con la literatura.
6. **Iluminacion**: Swaminathan et al. (2024, *The Plant Phenome Journal*)
   confirman que ni la autoexposicion ni la calibracion convencional
   compensan los cambios de iluminacion por nubosidad. Matiz que apoya seguir
   usando indices normalizados: las razones normalizadas (NDVI, NDRE, CI)
   reducen bastante la inexactitud y las pendientes de los modelos se
   mantienen entre condiciones de tiempo distintas. Es decir: comparar
   plantas DENTRO de una sesion es defendible; ENTRE sesiones necesita panel.
   Coincide exacto con el ICC (0.289 crudo -> 0.861 sin mision).
7. **ExG**: Woebbecke et al. (1995) sigue siendo estandar, y la literatura
   reporta la misma limitacion medida aqui -- rinde peor con iluminacion muy
   alta o muy baja, que es el 15-23 % de hoja BRILLANTE (reflejo especular)
   que ExG no capturaba.

**Lo que NO se encontro en la literatura**: alguien que resuelva la
transferencia de mascara RGB -> cubo MS entre sensores fisicos distintos con
campos de vision distintos a distancia proximal. Los trabajos con M3M o
MicaSense o bien vuelan alto (paralaje despreciable) o segmentan directo
sobre las bandas MS -- las dos alternativas ya se probaron y fallan aqui
(SAM2 sobre falso color segmenta la LONA en la mitad de los casos). La ruta
RGB + homografia no es preferencia, es necesidad de este montaje.

**Pendiente menor detectado**:
`salidas/segmentacion/tablas/comparacion_mascara_rgb.csv` y
`comparacion_segmentacion.csv` son del 2026-08-31 y describen versiones de
ExG anteriores al relleno de huecos y al crecimiento NIR. Son regenerables
(scripts 11 y 09) pero estan desactualizadas -- no las usa ninguna figura ni
el informe.

**Control extra, ahora disponible para los dos metodos**: `contraste_por_banda()`
no se llamaba desde el `__main__` del script 15 -- existia para exg (generado a
mano) y no para sam2, violando la regla de reproducibilidad. Agregado al main.
El resultado es una comprobacion independiente de ambas mascaras a la vez:

| banda | exg | sam2 |
|---|---|---|
| RE (730 nm) | +0.701 | +0.685 |
| NIR (860 nm) | +0.435 | +0.432 |
| G (550 nm) | +0.381 | +0.379 |
| **R (650 nm)** | **+0.156** | **+0.162** |

Mismo orden y casi los mismos valores con dos segmentadores construidos con
logicas distintas. Que R sea el mas debil es la firma de la clorofila (ver
12a ronda: sale positivo, no negativo, porque la lona es AZUL y el sensor MS
no tiene banda azul).

### Decimoquinta ronda: la Mision 4, el area foliar y el informe academico (2026-09-10)

Victor pregunto por que el GNDVI se mantiene en un rango angosto (0.44-0.55)
si visualmente las plantas pasan de muy verdes en M1 a muy cafes en M3-M4.
La pregunta era correcta y destapo dos cosas que el estudio no habia visto.

**PRIMERO: se decodifico la identificacion de planta en la Mision 4.** Sus
fotos no estan etiquetadas (no hay carpeta en `datos/`, solo en
`datos_crudos/Mision4_040822026/DJI_202608041126_001/`). La convencion de
campo es **numero de piedras sobre el palito = numero de planta**, en la
esquina inferior izquierda. Decodificado foto por foto y verificado
visualmente: es secuencial, `_0002` -> planta_01 hasta `_0009` -> planta_08.
El mapeo vive en `MISION_4` dentro del script 16.

**SEGUNDO: la memoria visual de Victor era correcta, pero el evento esta
FUERA de la ventana medida.** Script nuevo `16_color_rgb_misiones.py`:
colorimetria por tono (HSV) sobre las 4 misiones, con lo unico que existe
para las 4 fechas, la foto RGB.

| mision | % follaje verde | % senescente |
|---|---|---|
| M1 (07-06) | 91.8 | 7.6 |
| M2 (07-14) | 92.4 | 6.9 |
| M3 (07-20) | 94.8 | 4.7 |
| **M4 (08-04)** | **61.3** | **37.9** |

Entre M1 y M3 el color NO se degrada -- se mantiene o mejora levemente. El
colapso ocurre entre M3 y M4, en los 15 dias sin datos multiespectrales. O
sea: **el rango angosto de GNDVI no es un fallo del indice**, es que en la
ventana instrumentada las plantas de verdad seguian verdes. El veredicto
"no se detecta relacion clorofila-cadmio" describe 2 semanas, no el arco
completo del experimento.

**Y la caida es DIFERENCIAL POR VARIEDAD, mucho mas que por dosis:**

| variedad | caida de % verde M3->M4 |
|---|---|
| Nacional (P01-P05) | -27 a -57 puntos |
| CCN51 (P06-P08) | -8 a -10 puntos |

`planta_01` (control Nacional, SIN cadmio) es la que MAS pierde (-56.8). La
r con la dosis dentro de Nacional es +0.296, de signo contrario al que
predeciria toxicidad. Refuerza, con un dato nuevo e independiente, lo que ya
decia el GNDVI: la variedad separa, la dosis no.

**TERCERO, y es el hallazgo metodologico: EL AREA FOLIAR SE PIERDE DENTRO DE
LA VENTANA MEDIDA Y NINGUN INDICE LO VIO.** Normalizando el area de follaje
por el area de lona (referencia fisica de escala constante):

| variedad | cambio de area M1->M3 | M1->M4 |
|---|---|---|
| Nacional | **-16 % a -43 %** | -15 % a -66 % |
| CCN51 | +4 % a +8 % | +11 % a +28 % |

Las Nacional pierden hasta 43 % de su area foliar ENTRE M1 Y M3 -- dentro del
periodo instrumentado -- mientras las CCN51 crecen. GNDVI no lo registra
porque es una medida INTENSIVA: promedia el color de los pixeles de hoja que
sobreviven y no sabe cuantos son. Una planta que pierde media hoja pero
conserva verde la otra media da el mismo GNDVI.

**Es el argumento mas fuerte del proyecto para agregar una metrica
estructural**: se obtiene de la misma foto RGB, es trivial de calcular, y
habria detectado el deterioro desde M1.

**DOS ERRORES PROPIOS, detectados al validar visualmente antes de reportar.**
La primera corrida daba M1 con 78.5 % de verde (frente a 91.8 % real) y
sugeria una falsa mejora M1->M3:
1. **El concreto entraba como hoja seca.** El piso tiene tono calido (H
   10-25) y saturacion suficiente para pasar el filtro de follaje; aparecia
   como manchas en las esquinas, contadas como senescente. Corregido
   restringiendo el analisis al interior del rectangulo de la lona.
2. **El area en % del marco no es comparable entre misiones.** La camara se
   monta a mano y la distancia cambia (visible: en M1 la lona ocupa mas
   encuadre). Corregido normalizando por el area de lona; verificado que la
   lona ocupa 62.3-65.0 % del marco en las 4 misiones (sigma <= 3.9), o sea
   que la distancia fue consistente y el cociente es interpretable.

**NO se uso ExG para esta segmentacion, a proposito.** ExG mide exceso de
verde: una hoja canela tiene ExG negativo y desapareceria de la mascara --
justo el pixel que este analisis quiere contar. Usar ExG habria sesgado el
resultado hacia "no pasa nada". Se uso una mascara de follaje por tono que
acepta verde Y senescente.

**MATRIZ DE CONFUSION -- la pregunta del supervisor de Victor.** No es lo
mismo que una matriz de correlacion: la de correlacion mide asociacion entre
variables continuas, la de confusion evalua un CLASIFICADOR. Aqui si aplica,
y de hecho ya se venian calculando cantidades derivadas de ella sin nombrarla
(pureza = precision, recobrado = sensibilidad). Calculada explicitamente
contra la referencia HSV, acumulada sobre las 24 tomas:

| metodo | VP | FP | FN | precision | sensibilidad | F1 | kappa |
|---|---|---|---|---|---|---|---|
| espectral | 10,548,659 | 1,302,937 | 4,375,630 | 89.01 % | 70.68 % | 78.79 | 0.757 |
| **exg** | 12,776,307 | **635** | 2,147,982 | **99.995 %** | 85.61 % | 92.24 | 0.911 |
| sam2 | 13,375,249 | 337,274 | 1,549,040 | 97.54 % | **89.62 %** | **93.41** | **0.924** |

**Matiz importante que hay que sostener**: por F1 y kappa gana SAM2, no ExG.
Pero los dos errores NO son simetricos para este objetivo: un falso positivo
mete lona en el promedio del indice y SESGA el valor; un falso negativo solo
reduce el tamano muestral sobre ~560 mil pixeles por toma, sin sesgar. La
metrica pertinente es la precision, donde ExG tiene 635 falsos positivos
sobre 12.8 millones (5e-5). Se mantiene ExG, ahora con el argumento
explicito de por que F1 no es el criterio adecuado aqui.
Tabla nueva: `matriz_confusion.csv`.

**INFORME ACADEMICO**: `entregables/informe_tecnico/main.tex` + `main.pdf`
(37 paginas), con el formato LaTeX institucional de EPN/ATA que Victor
proporciono. Autor: Ing. Victor Berrazueta; supervisor: PhD. Esteban
Valencia. Diez secciones: caracterizacion del sensor con comparacion de la
banda RE contra MicaSense/Parrot/Sentinel-2, preprocesamiento, los tres
metodos de segmentacion con su cadena secuencial, validacion por matriz de
confusion, calculo e interpretacion de los 8 indices, seleccion de indice por
tres criterios independientes, resultados con mapas de calor, analisis
estadistico completo, la colorimetria de M4, y discusion contra 18
referencias. Compila limpio con MiKTeX (pdflatex), sin referencias ni citas
indefinidas, 0 overfull boxes.

**Sobre la banda RE, dato nuevo para el informe**: la comparacion de posicion
espectral quedo tabulada -- M3M 730 nm, MicaSense RedEdge-MX/Altum 717 nm,
Parrot Sequoia 735 nm, Sentinel-2 B5 705 nm / B6 740 nm. El M3M esta sobre el
hombro NIR, no en la pendiente del borde rojo, que es donde se formularon los
indices clasicos. Explica por que aqui son los peores sin contradecir la
literatura.

### Decimosexta ronda: descriptivos por mision, variacion entre misiones y R^2 (2026-09-14)

Victor pidio (a) mas decimales en los mapas de calor y una coloracion que
refleje las diferencias, (b) para cada planta y cada mision: media, mediana,
minimo, maximo, rango, SD y varianza -- el informe solo daba la mediana de
GNDVI por mision y, para NDVI y CI_RE, un promedio GLOBAL de las tres
misiones --, (c) mapas de calor tambien para la media, (d) una figura de
cuanto vario cada indice entre misiones, identificando cual sirve mas, y
(e) si R^2 es valido en este estudio y en la seccion de segmentacion.

**El mapa de calor anterior tenia tres defectos, no solo los decimales.**
`graficar_heatmap()` (script 05) usaba `:.2f` (GNDVI 0.4715 y 0.4721 salian
ambos 0.47), el mapa `RdYlGn` -- DIVERGENTE rojo-amarillo-verde para una
MAGNITUD, no distinguible con daltonismo rojo-verde -- y elegia el color del
texto por posicion en la escala, asi que ponia texto blanco sobre el amarillo
claro del centro. Corregido: 4 decimales, rampa SECUENCIAL de un tono (azul
100-700 de la paleta validada) ajustada al rango real, texto elegido por la
luminancia WCAG de la celda. Regenerados para los 3 metodos desde sus CSV,
sin reprocesar. Los mapas de color quedaron en `paleta.py`, compartido.

**`17_descriptivos_mision.py` nuevo.** Todo sale de los `_px.npy` (TODOS los
pixeles de la mascara de produccion, 387,284 a 1,011,849 por toma, sin
submuestrear) y se VERIFICA contra `indices_maestro.csv` antes de escribir
nada: diferencia maxima de la mediana 8.3e-17. Emite `descriptivos_mision.csv`
(72 filas), `variacion_misiones.csv`, las tablas LaTeX que el informe incluye
con `\input` (los numeros nunca se transcriben a mano) y las figuras.

**MIN, MAX Y RANGO se entregan con advertencia, porque no describen la
hoja.** Los fijan unos pocos pixeles de borde o de denominador casi nulo:
GNDVI tiene rango absoluto medio 1.1371 contra 0.5534 del 98 % central
(p01-p99); en CI_RE el maximo llega a 21.46 con p01-p99 medio de 3.50. Cada
tabla lleva p01 y p99 como extremos de lectura.

**Lo que dicen las tablas:**
- La media queda por DEBAJO de la mediana en 20/24 tomas de GNDVI (-0.0041
  en promedio) y en 24/24 de NDVI (-0.0168): cola hacia valores bajos (borde,
  sombra parcial). En CI_RE es al reves en 24/24 (+0.2308): la cola alta que
  dejan los pixeles no saturados. La mediana es el estadistico adecuado.
- SD de GNDVI dentro de la toma: 0.1044-0.1269, estable entre plantas y
  misiones. SD de CI_RE: 0.36-1.59, un factor 4.4 -- la saturacion otra vez.

**Mapas de media y mediana con ESCALA COMPARTIDA** entre los dos paneles, a
proposito: con escalas independientes la diferencia sistematica media <
mediana desaparece. En GNDVI la mision M1 es la mas baja en las 8 plantas,
en media y en mediana. **Dos afirmaciones que iba a escribir y no se
sostenian, verificadas celda por celda antes de ponerlas en el informe**: (1)
en NDVI M1 NO es la mas baja en todas -- planta_07 baja en M3 en ambos
estadisticos, y planta_02 en la media por 0.0002; (2) planta_06 NO es la mas
baja de GNDVI en las tres misiones -- en M2 lo es planta_07, por 0.0058. El
ranking "planta_06 siempre la mas baja" que venia arrastrandose desde agosto
es cierto en M1 y M3, no en M2.

**VARIACION ENTRE MISIONES -- dos versiones, y la que sirve es la relativa.**
    delta bruto     x_Mb - x_Ma
    delta relativo  delta bruto - promedio del delta de las 8 plantas
El bruto responde "cuanto cambio", pero esta dominado por el componente comun
de la sesion: la mediana de GNDVI sube +0.0442 en promedio de M1 a M2 (las 8
sin excepcion), baja -0.0049 de M2 a M3, acumula +0.0392. El relativo le
resta eso y deja lo propio de cada planta.

Se evaluaron tres representaciones: serie temporal (8 lineas que se cruzan,
el valor exacto no se lee, el desplazamiento comun domina), mancuernas (un
panel por transicion) y **mapa de calor DIVERGENTE anotado** (signo, magnitud
y valor exacto de las 24 combinaciones en una vista, admite la version
relativa). Adoptado el ultimo, con azul = aumento, rojo = disminucion, gris =
sin cambio, brazos iguales y escala simetrica; bruto y relativo con escalas
independientes. Figura 2x2 por indice (GNDVI y NDVI; CI_RE excluido).
**Recomendacion de lectura: el panel de delta relativo de la mediana.**

**Lo que muestra:**
- El delta relativo es del orden del ruido. Maximo en GNDVI (mediana)
  +0.0241 (planta_06, M1->M2); referencia aproximada sqrt(2)*sigma_res = 0.013
  con sigma_res = 0.0092. 7 de 24 celdas la superan, ninguna por mas de 1.9x.
  Es orientativo, no una prueba: el residual incluye la interaccion.
- **No hay patron de dosis: el signo se invierte entre transiciones.** r entre
  dosis y delta relativo (Nacional, mediana GNDVI): -0.787 en M1->M2, +0.667
  en M2->M3, -0.199 acumulado. Una respuesta a dosis mantendria el signo. Los
  dos controles otra vez en extremos opuestos en M1->M3 (planta_01 -0.0126,
  planta_06 +0.0189).
- Media y mediana pueden discrepar en la variacion: planta_04 GNDVI M1->M2
  relativo +0.0221 sobre la media, +0.0084 sobre la mediana. Leer sobre la
  mediana.

**Tres errores propios de figura, detectados al mirar el render:**
1. Con `sharey=True`, llamar `invert_yaxis()` en cada panel invierte el eje
   COMPARTIDO dos veces: planta_08 quedaba arriba y el subtitulo decia
   "Nacional arriba". Los valores si correspondian a su etiqueta. Corregido
   invirtiendo solo si no lo esta.
2. Figuras de 13 pulgadas escaladas al ancho de pagina: los numeros de 8.5 pt
   impresos quedaban en ~3.9 pt. Reducidas a ~10 pulgadas con fuentes de
   10.5 pt -> ~6.5 pt impresos.
3. La longtable partia una planta entre paginas (planta_07 quedaba con M3
   sola arriba de la pagina siguiente; planta_04 perdia su etiqueta). Corregido
   con `\\*` entre las filas de una misma planta. Y los encabezados agrupados
   de una linea eran mas anchos que sus columnas y ensanchaban p99; ahora en
   dos lineas con `\shortstack`.

**R^2 -- VERIFICADO CON LOS DATOS DE PIXEL, respuesta a la pregunta de Victor.**
Se reconstruyo la suma de cuadrados exacta de los 13.4 millones de pixeles a
partir de n, media y varianza por toma (SS_dentro = sum (n-1) s^2, SS_entre =
sum n (media - media global)^2), sin recargar pixeles. Chequeo de
consistencia: R^2 de mision+planta a nivel toma = 0.9425, o sea residual
5.75 % -- identico a la descomposicion de varianza ya reportada.

1. **A nivel pixel, R^2 NO sirve para comparar factores del experimento.**
   El 94.7 % de la varianza de pixel de GNDVI (97.3 % en NDVI) esta DENTRO de
   cada foto. Ningun modelo con predictores de planta/mision/dosis puede
   explicar mas que el TECHO de 5.27 % (2.67 % NDVI), que es el R^2 de usar
   la toma misma como factor. Ademas los pixeles no son independientes (Moran
   0.79) y la unidad experimental es la planta: cualquier p-valor a nivel
   pixel es pseudo-replica con n=13 millones.

2. **A nivel toma (n=24 medianas) SI es valido, y da la version cuantitativa
   de la conclusion principal.** Modelos con el MISMO numero de predictores,
   comparables directamente:

   | GNDVI, p=1 | R^2 |    | GNDVI, p=3 | R^2 | R^2 ajust. |
   |---|---|---|---|---|---|
   | variedad | **0.321** |  | mision + variedad | **0.771** | 0.736 |
   | control/tratada | 0.071 |  | mision + control | 0.521 | 0.449 |
   | dosis (lineal) | **0.0002** |  | mision + dosis | 0.450 | 0.367 |

   Con distinto numero de predictores se usa R^2 ajustado: agregar la dosis a
   mision+variedad sube R^2 de 0.7705 a 0.7783 pero el AJUSTADO BAJA de 0.7361
   a 0.7317 -- la dosis no aporta nada. La variedad explica el 65 % de la
   varianza entre plantas (0.321/0.493); la dosis, el 0.04 %.

   Salvedad: las 24 tomas no son independientes (3 misiones por planta), asi
   que R^2 es DESCRIPTIVO; los F-test de OLS sobre esas 24 filas estarian mal
   (n efectivo 8 para factores de planta). Para inferencia: modelo mixto con
   planta como efecto aleatorio.

3. **NDVI ordena distinto, y hay que decirlo.** p=1: control/tratada 0.281,
   dosis 0.146, variedad 0.040. Pero el SIGNO va contra la hipotesis: las
   tratadas tienen NDVI MAYOR que los controles (+0.0191) y la pendiente de
   dosis es positiva (+0.0053 por ug/L). Coherente con que los dos controles
   son las dos plantas de NDVI mas bajo. No es senal de cadmio.

4. **En segmentacion, R^2 NO es la metrica de la clasificacion** -- el
   resultado es binario (hoja/no hoja) y lo correcto es la matriz de
   confusion de la 15a ronda. **Si se puede usar para comparar SALIDAS
   CONTINUAS entre metodos, pero mide correlacion, no acuerdo**:

   | comparacion | R^2 | sesgo medio | CCC de Lin |
   |---|---|---|---|
   | GNDVI mediana ExG vs SAM2 | 0.989 | -0.0013 | 0.992 |
   | GNDVI mediana ExG vs espectral | 0.729 | +0.0027 | 0.841 |
   | area de mascara ExG vs SAM2 | **0.968** | **+1.27 pts** | **0.910** |
   | ExG vs ExG + 0.05 (sesgo artificial) | **1.000** | +0.05 | **0.410** |

   El area de SAM2 correlaciona casi perfecto con la de ExG pero es
   sistematicamente 1.27 puntos del encuadre MAYOR (rellena huecos) -- R^2 no
   lo ve, la concordancia de Lin si. El caso artificial lo demuestra: sesgo
   constante, R^2 = 1. **Para decir "dos metodos dan el mismo numero" se usa
   el CCC de Lin o Bland-Altman, no R^2.**

No se agrego la parte de R^2 al informe -- era una pregunta de verificacion;
queda documentada aqui con los numeros por si se decide incorporarla.

**Informe**: seccion 7 reescrita (7.1 descriptiva completa en tres longtables
con p01/p99, 7.2 mapas de media y mediana, 7.3 variacion entre misiones con
tabla comparativa de representaciones y recomendacion de lectura). 42
paginas, 0 errores, 0 referencias indefinidas, 0 overfull boxes.

### Decimoseptima ronda: Mision 4 en la severidad por color (2026-09-24)

Arquitectura hibrida a pedido de Victor: M4 entra a los scripts 19 y 20 (color)
y el 21 (GNDVI) la omite con `[AVISO] Misión 4 omitida: No contiene banda NIR
para GNDVI`.

- **`22_ingesta_mision4.py` nuevo**: copia las 8 fotos M4 (mapeo por piedras
  de `MISION_4` del script 16) a `datos/planta_XX/visita_2026-08-04/` con su
  nombre DJI original, y genera el `.npz` con SAM2 sobre la foto NATIVA
  (5280x3956, `forma` lo indica). Caja de prompt = follaje del 16 conectado al
  prior ExG (la caja ExG sola cubria 69 % del follaje de planta_02; la del
  follaje solo hacia segmentar la lona). `prod_sam2` = SAM2 - lona azul -
  V<30 (analogo sin NIR del veto de lona + filtro de sombra de produccion;
  quita la tierra de la maceta, 5-17 % de la mascara). `sam2` crudo se guarda
  al lado. **No es metodologicamente identica a M1-M3** (sin crecimiento NIR).
- **Script 19**: toma sin `*_MS_G.TIF` = solo RGB -> sin homografia,
  `Inliers_Registro_RGB_MS`="RGB Nativo", `Marco_Coordenadas`=RGB_nativo,
  coordenadas en px nativos. Radio 40 -> 80 px MS; en M4 se escala por la
  escala RGB/MS mediana de las homografias M1-M3 de esa planta (1.58-1.73 ->
  127-139 px nativos), misma area fisica. Filtros antipiso NUEVOS (no existian
  en el codigo): centro valido solo si >=85 % del circulo es mascara con V>=30;
  afecta solo la ubicacion de S1-S4. Las 128 submuestras quedaron dirigidas.
- **Script 20**: M4 en CIELAB contra los centroides M1 de su planta, sin
  homografia; lee las coordenadas nativas del CSV del 19.
- Verificado contra respaldo previo: nivel 1 de M1-M3 IDENTICO en 19, 20 y 21
  (y lineas base M1 identicas). Solo cambian las submuestras (radio 80).
- Resultado M4 (19, severidad HSV, cambio vs M1): Nacional +26 a +54 pts,
  CCN51 -1 a +7 pts. Coincide con el colapso por variedad del script 16.
- `05_lote_indices.py` imprime "SALTADA" para las 8 carpetas M4 (sin TIF): esperado.

### Decimoctava ronda: linea base ABSOLUTA planta_01 M1 (2026-09-25)

> **ELIMINADO el 2026-09-30** (vigesimoprimera ronda): script y salidas borrados. Se conserva el registro como historial.


`23_severidad_lineabase_absoluta.py` nuevo, sin tocar 19-22 (verificado por
SHA-256 antes/despues). Igual que el 20, pero con UNA sola linea base para las
32 tomas: los centroides CIELAB de `planta_01`/M1 (entrenamiento HSV del 19).
Importa en solo lectura las funciones puras del 20 (`preparar_toma`,
`extraer_linea_base_planta`, `clasificar`, `cargar_coordenadas_19`...). Salidas
en `salidas/severidad_lineabase_absoluta/`; columna `Cambio_vs_Planta01_M1_pts`.
Verificado: mascara identica al 19 (32/32), coordenadas identicas (128
submuestras), planta_01 identica al 20 (4/4 tomas), 1,272 chequeos sin fallos.

- Referencia: planta_01 M1 = 22.48 %. M4: Nacional 37-73 %, CCN51 14-21 % --
  mismo patron por variedad que el 16 y el 19.
- CUIDADO: el centroide "Cafe" de planta_01 M1 (#495C73) es en realidad AZUL en
  CIELAB (h_ab 266 deg): el residuo "necrosis" del 19 en esa toma es sobre todo
  sombra/lona, no tejido cafe. Ya pasaba en el 20 para planta_01.
- Con regla comun la severidad entre plantas SI es comparable, pero absorbe la
  diferencia de color intrinseca entre variedades (CCN51 frente a un verde de
  Nacional).

### Decimonovena ronda: umbral GNDVI ABSOLUTO planta_01 M1 (2026-09-25)

> **ELIMINADO el 2026-09-30** (vigesimoprimera ronda): script y salidas borrados. Se conserva el registro como historial.


`24_severidad_gndvi_lineabase_absoluta.py` nuevo, sin tocar 19-23 (SHA-256
antes/despues). Igual que el 21, pero con UN solo umbral para las 24 tomas:
mediana GNDVI de `planta_01`/M1 = **0.4706** (1,144,138 px, capa prod_sam2).
Importa en solo lectura las funciones puras del 21 (cubo -> GNDVI, mascara,
listado que omite M4 con su aviso). Salidas en
`salidas/severidad_gndvi_lineabase_absoluta/`; `Cambio_vs_Planta01_M1_pts` =
severidad - 50.0. Verificado: planta_01 M1 = 50.00 % exacto, planta_01
identica al 21 (3/3), mediana por toma = indices_maestro sam2 (24/24),
coordenadas del 19 identicas (96), 836 chequeos sin fallos.

- La severidad BAJA de M1 a M2 en las 8 plantas (p. ej. planta_01 50.0 ->
  33.1): es el salto comun de GNDVI M1->M2 ya documentado (efecto de mision /
  iluminacion), NO recuperacion.
- planta_06 (control CCN51) es la mas "danada" en M1 (68.5 %). Las 3 CCN51
  quedan por encima de todas las Nacional en M1 y M2; en M3 casi (planta_08
  40.5 % < planta_03 41.6 %). El umbral comun mide sobre todo la brecha de
  variedad, igual que GNDVI_mediana.

### Vigesima ronda: scripts 20 y 21 -- N constante, grupos y nomenclatura "mascara" (2026-09-28)

- **N pixeles constante por RAREFACCION** (`rarefaccionar()`): submuestreo
  uniforme sin reemplazo, semilla 20260928 + crc32 de la toma, hasta la mascara
  mas chica de la corrida (20: 399,156 px sobre 32 tomas; 21: 399,064 px sobre
  24), o `--n-pixeles`. Se aplica al preparar, ANTES de linea base / umbral y
  severidades. Se descarto redimensionar: inventa pixeles mezcla en bordes,
  nunca da area exacta y mueve el marco de las coordenadas del 19. Efecto
  medido: severidades a ~0.1 pts de las anteriores; mediana GNDVI rarefactada vs
  completa dif. max 3.3e-4. La severidad ya era una proporcion: la rarefaccion
  iguala tamano de muestra y conteos absolutos, no cambia lo que se estima.
- **Grupos**: mascara_01-05 Nacional, 06-08 CCN51; mapas/submuestras/figuras/
  tablas separados en `<grupo>/`, una grafica general por grupo,
  `resumen_severidad[_gndvi]_por_grupo.csv`.
- **Salidas dicen `mascara_XX`**; los datos se siguen leyendo de `planta_XX`.
- Tablas combinadas renombradas a `..._mascaras.csv`: los cruces 23->20 y
  24->21 ahora se omiten con aviso (sus funciones importadas no cambiaron;
  19, 22, 23 y 24 intactos por SHA-256).
- **Orden taxonomico forzado** (misma fecha): el bucle de preparacion de 20 y 21 ya no
  depende del orden alfabetico del glob -- ordena las tomas por `clave_taxonomica`
  (Nacional 01-05 -> CCN51 06-08, luego visita), y `resumen_por_grupo()` verifica que
  Nacional va arriba. Re-corridos: todos los CSV identicos a los previos (la semilla de
  rarefaccion es por toma, no depende del orden).
- **`grafica_evolucion()` auditable** (2026-09-29): recuadro sobre el eje con la linea base
  de SU M1 -- en el 20 los 3 hex con muestra de color, en el 21 "Umbral GNDVI (Mediana
  propia M1)" a 4 decimales. Se leen de la fila `Es_Linea_Base` y se verifica que todas
  las filas de la mascara lleven el mismo valor. Solo presentacion: CSV identicos.
- **`grafica_general()` del 21** (2026-09-29): sobre la linea del 50 % de cada mascara se
  imprime su umbral GNDVI real ("Umbral: 0.XXXX", verificado unico por mascara). La
  etiqueta "50 % = M1 por definicion" paso al pie (chocaba con mascara_05); titulo y
  pie en dos lineas (se cortaban en la figura CCN51, mas angosta).
- **CUARTEO** (2026-09-29), agregado a 20 y 21 sin tocar N1/N2/rarefaccion: la mascara
  EVALUADA (rarefactada) se parte en Q1-Q4 por la cruz que pasa por su centroide (media de
  X, Y; Q1 sup-izq, Q2 sup-der, Q3 inf-izq, Q4 inf-der). Columnas `Cuarteo_Centro_X/Y_px`,
  `Q{1-4}_Pixeles_Totales/_Danados/_Severidad_pct`, `Cuarteo_N_Cuadrantes_Validos`,
  `Severidad_Promedio_Cuadrantes_pct` (media ARITMETICA de los Q validos; Q vacio = NaN).
  Auditoria: particion exacta + recuento independiente por recorte. OJO: el promedio
  pesa igual a los 4 cuadrantes, asi que NO es la severidad global (media ponderada):
  difiere -3.90..+2.42 pts en el 20 y -2.75..+1.88 en el 21. Todas las columnas previas
  de los CSV quedaron identicas. La figura va APARTE (mismo dia, a pedido): el mapa
  principal volvio a no llevar cuarteo; `figura_submuestra_cuarteo()` guarda
  `submuestras_cuarteo/<Nacional|CCN51>/<toma>_cuarteo.png` (sin prefijos 1_/2_: ninguna
  carpeta de grupo los usa) con centroide marcado, cruz amarilla y Q1-Q4.
- Limpieza de salidas tolerante a archivos bloqueados (unidad de red): avisa y
  sigue. Quedaron 2 PNG viejos + `submuestras/planta_08/` en el 21 que estaban
  abiertos en otro programa.

### Vigesimoprimera ronda: limpieza de experimentos descartados (2026-09-30)

A pedido de Victor se eliminaron los metodos de linea base ABSOLUTA, descartados:
- **Borrados**: `23_severidad_lineabase_absoluta.py`, `24_severidad_gndvi_lineabase_absoluta.py`
  (no se pudo confirmar que esten en git: el repo en la unidad de red da error de
  "dubious ownership" y `git log` no respondio) y sus salidas completas `salidas/severidad_lineabase_absoluta/` y
  `salidas/severidad_gndvi_lineabase_absoluta/` (no versionadas; habria que re-correr los scripts).
- **Imagenes del 19 borradas**: `salidas/severidad_color/{mapas,submuestras,figuras}/`. Se
  regeneran si se vuelve a correr el 19. **Se conserva `severidad_color/tablas/`**: el 20 y el 21
  leen de ahi las coordenadas S1-S4 (`severidad_color_submuestras.csv`). El script 19 tampoco se
  toca: el 20 lo importa (solo usa `REGISTRO_RGB_NATIVO`; importarlo no lee ni crea carpetas).
- Liberados 162 MB. Verificado despues del borrado: SHA-256 identico en 19-22 y en el CSV de
  coordenadas; las carpetas `severidad_color/tablas/`, `severidad_lineabase_m1/` y
  `severidad_gndvi_lineabase_m1/` sin cambios (nombre, tamano y fecha de cada archivo); el 20
  sigue importando el 19 y carga coordenadas de las 32 tomas. Ningun script vigente referenciaba
  al 23 o al 24 (la dependencia era la inversa: 23 importaba del 20 y 24 del 21).

### Vigesimosegunda ronda: N por grupo y reportes de cuarteo en 20 y 21 (2026-10-01)

Sin tocar Delta E, umbrales GNDVI ni S1-S4; solo asignacion de N y reportes.
- **Rarefaccion INDEPENDIENTE por grupo** (`n_objetivo_por_grupo()`): N = mascara mas chica
  DE CADA grupo. 20: Nacional 544,438 / CCN51 399,156 px. 21: Nacional 543,111 / CCN51
  399,064 px. Antes las Nacional bajaban al N de la CCN51 mas chica. `--n-pixeles` sigue
  siendo comun a ambos grupos y debe caber en los dos. La severidad solo es de igual N
  DENTRO de un grupo.
- **Verificado contra respaldo**: las filas CCN51 salen IDENTICAS (su N no cambio y la
  semilla es por toma); Nacional se mueve <= 0.10 pts (20) y <= 0.08 pts (21) en severidad
  global, umbral GNDVI <= 2.1e-4: es ruido de rarefaccion, no cambio de metodo. 0 fallos
  de auditoria en los dos.
- **Cuarteo aislado**: `tablas/<grupo>/evolucion_cuarteo_<grupo>.csv` (Toma, Mascara, Grupo,
  Mision, Visita + 17 columnas de cuarteo) y `figuras/<grupo>/cuarteo/
  Evolucion_Cuarteo_mascara_XX.png` (`grafica_evolucion_cuarteo()`): lineas Q1-Q4 con
  marcador distinto cada una + promedio punteado; el valor del promedio va en la etiqueta
  del eje X (sobre el punto tapaba marcadores). Paleta azul/naranja/aqua/amarillo validada
  con validate_palette.js; aqua y amarillo < 3:1 contra el fondo, compensado con marcadores
  y la tabla.
- **Barras de cuarteo** (misma fecha, a pedido): `graficar_barras_cuarteo_por_planta(d)` en 20
  y 21, llamada una vez por grupo. Una figura por mascara: Q1-Q4 agrupadas por mision +
  segmento discontinuo = severidad GLOBAL de la hoja entera (N1, ponderada por pixel, no el
  promedio de cuadrantes). Sale en `figuras/<grupo>/cuarteo/barras_mascara_XX.png`
  (`mascara_XX` por la convencion de la 20a ronda; el pedido decia `planta_XX`). Verifica que
  cada barra mida exactamente el valor del CSV. Tablas identicas antes/despues (diff -r).
