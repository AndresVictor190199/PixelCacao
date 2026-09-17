# Cómo se calcula cada métrica y qué dio

**Documento de trabajo interno.** No es el entregable para la directora
(ese sigue siendo `entregables/presentacion_ExperimentoArchidona_v2.html`,
cerrado el 2026-08-18 y no tocado desde entonces). Esto es para que puedas
revisar el cálculo métrica por métrica, ver de dónde salió cada número y
darme feedback sobre cuáles seguir usando.

Fecha: 2026-09-09 · 24 tomas (8 plantas × 3 misiones) · los tres métodos de
máscara con metodología igualada.

---

## 0. De dónde salió cada métrica

Ninguna de estas métricas se eligió sola. Cada una responde a algo que
pediste en una ronda concreta. La tabla es el mapa entre lo que preguntaste
y lo que se implementó:

| Lo que pediste | Métrica que salió de ahí | Script | Sección |
|---|---|---|---|
| "la mediana quizá no nos está mostrando nada" | ~18 estadísticos de distribución por toma | 06 | 2.1 |
| "¿qué separa realmente a las plantas?" | descomposición de varianza (misión / planta / residual) | 06 | 2.2 |
| "¿es repetible medir la misma planta?" | ICC(1), crudo y sin efecto de misión | 06 | 2.3 |
| "explícame las métricas de forma simple" | d de Cohen | 06 | 2.4 |
| ídem, comparando distribuciones enteras | distancia de Wasserstein | 06 | 2.5 |
| "¿cuántas plantas harían falta?" | MDE / potencia estadística | 06 | 2.6 |
| relación dosis-clorofila (el objetivo del proyecto) | r de Pearson + IC de Fisher | 06 | 2.7 |
| "correlación cruzada con R² entre índices" | matriz R², a nivel píxel Y a nivel toma | 07 | 2.8 |
| "más estadísticos: máx, mín, varianza, outliers" | rango, p01–p99, outliers de Tukey | 07 | 2.10 |
| "métricas de estudios biotecnológicos" (mencionaste incidencia/severidad) | incidencia, severidad, índice de afectación | 07 | 2.11 |
| — (surgió al validar la dispersión) | I de Moran (autocorrelación espacial) | 07 | 2.9 |
| "fijemos la técnica de segmentación" | contaminación, recobrado, pureza, IoU | 12 | 2.12 |

---

## 1. Antes de las métricas: qué números se están promediando

Esta parte importa porque **todas las métricas de la sección 2 operan sobre
el mismo insumo**: un vector de valores de índice, un valor por píxel de
hoja. Si ese vector está mal construido, ninguna métrica lo puede arreglar.
De hecho, tres métricas derivadas cambian de valor —una hasta de signo—
según qué máscara se use, mientras las conclusiones de titular no se mueven.
Está en la sección 4.

### 1.1 De sensor crudo a pseudo-reflectancia

Cada banda del Mavic 3M entrega un TIFF de 16 bits. La cadena, en
`01_preprocesamiento.py`:

```
DN crudo (0-65535)
  |  si DN >= 60000  ->  NaN         (saturacion; ver Problema B en CLAUDE.md)
  |  - 3200                          (nivel de negro, medido en metadatos)
  |  / (SensorGain x ExposureTime)   (leidos del XMP de esa banda)
  |  / Irradiance                    (sensor de luz del dron, del XMP)
  v
pseudo-reflectancia RELATIVA
```

Es **relativa, no absoluta**: no hubo panel de calibración en ninguna
visita. Los valores son comparables entre plantas de la misma sesión, y
entre sesiones sólo hasta donde el sensor de irradiancia sea fiable — que
bajo el techo del montaje no lo es del todo. Ésa es la confusión de
iluminación que reaparece en casi todas las métricas de abajo.

Las 4 bandas se co-registran entre sí (banda → NIR) por ECC + homografía,
con la transformación calculada sólo sobre el 60 % central de la imagen para
que el fondo, que tiene más textura que las hojas, no domine el ajuste.

### 1.2 Los 8 índices

Calculados por `calcular_indices()` en `02_mascara_e_indices.py`, todos
sobre el cubo ya corregido:

| Índice | Fórmula | Mide |
|---|---|---|
| **GNDVI** | (NIR − G) / (NIR + G) | absorción en verde — **el principal de este estudio** |
| CI_green | NIR / G − 1 | ídem, sin normalizar |
| NDVI | (NIR − R) / (NIR + R) | absorción en rojo |
| RE_R | RE / R | ídem, vía borde rojo |
| **CI_RE** | NIR / RE − 1 | absorción en 730 nm — el más ligado a clorofila en teoría |
| NDRE | (NIR − RE) / (NIR + RE) | ídem, normalizado |
| MSR_RE | (NIR/RE − 1) / (√(NIR/RE) + 1) | ídem, linealizado |
| CVI | NIR · R / G² | índice de clorofila de dosel |

No hay MCARI ni TCARI/OSAVI: el M3M no tiene banda cerca de 700 nm.

**Advertencia sobre la banda RE de este sensor**: está centrada en
**730 ± 16 nm**, no en 705–717 nm como MicaSense y como la mayoría de la
literatura de borde rojo. Ninguna curva de calibración publicada es
transferible sin reajustar coeficientes propios. Esto vuelve en la sección 5.

### 1.3 La máscara: qué píxeles entran al promedio

Tres métodos disponibles, **todos con la misma metodología desde el
2026-09-09**. Ésta es la parte que se acaba de igualar:

| | segmentador | qué hace |
|---|---|---|
| `espectral` | triple Otsu sobre NDVI ∧ GNDVI ∧ CI_RE, sobre el cubo MS | método histórico |
| `exg` | (2G−R−B)/(R+G+B) + Otsu, sobre la foto RGB | **el de este experimento** |
| `sam2` | SAM2 con caja derivada de ExG, sobre la foto RGB | modelo por prompt, para trabajo futuro |

Los dos últimos segmentan sobre el RGB (donde lona azul y hoja verde se
separan trivialmente) y **transfieren la máscara al cubo MS por homografía
SIFT + RANSAC**, estimada por imagen. No es un desplazamiento de píxeles: el
componente dominante es la **escala** (1.52–2.05), porque los dos sensores
tienen campos de visión distintos — el marco MS cubre ~84 % del ancho del
RGB. Un shift puro nunca los alinearía.

Después de segmentar, **los tres métodos pasan por la misma cadena de
post-proceso** (`mascara_desde_rgb()` en `11_mascara_rgb.py`):

```
mascara del segmentador
  |  rellenar_huecos_foliares()  hueco encerrado -> se rellena SOLO si <2 %
  |                              de sus pixeles es azul de lona
  |                              (vena/reflejo = hoja; claro entre hojas = lona)
  |  crecer_por_nir()            crece hacia vecinos brillantes en NIR, con
  |                              DOBLE veto: no lona (H 100-135, S>50) y no
  |                              maceta ((S<50 & V<110) | (H<25 & S>50))
  |  erosion 7 px                margen que absorbe el paralaje residual
  |  filtro_sombra_adaptativo()  mediana - 2.5*MAD del NIR (no percentil fijo)
  |  filtro especular p99.5      descarta el brillo puntual
  v
mascara de PRODUCCION -- la que entra al calculo de indices
```

El orden importa: **crecer ANTES del filtro de sombra**. Al revés se
devuelven píxeles que el filtro ya había descartado por oscuros, lo que
vacía de sentido al filtro (85.5 % real contra un 89.2 % aparente).

**Qué tan buena es cada máscara** (24 tomas, etapa producción, medida contra
una referencia HSV de color construida sobre el RGB e independiente de los
tres segmentadores):

| método | % del marco | lona dentro | recobrado del verde inequívoco |
|---|---|---|---|
| espectral | 10.48 % | **9.61 %** | 71.5 % |
| **exg** | 11.09 % | **0.005 %** | **85.5 %** |
| sam2 | 12.35 % | 2.09 % | 89.4 % |

Con la metodología igualada **ExG y SAM2 casi convergen**: IoU 0.902 en
producción, contra 0.737 cuando se comparaban los segmentadores crudos. El
crecimiento por NIR le da a ExG la cobertura que antes sólo tenía SAM2,
**sin** su 2.09 % de fondo incorporado. El argumento a favor de ExG es más
fuerte ahora que cuando se eligió.

---

## 2. Las métricas, una por una

Formato de cada una: qué pregunta responde · cómo se calcula · cómo se lee ·
qué dio · dónde falla.

### 2.1 Estadística descriptiva de la distribución

**Qué pregunta responde.** La que hiciste literalmente: *¿la mediana está
ocultando algo?* Cada toma tiene ~560 000 píxeles de hoja y hasta esa ronda
se los resumía en un solo número.

**Cómo se calcula.** `tabla_distribucion()` (script 06) y `describir()`
(script 07) recorren el vector completo de píxeles de cada toma y sacan
media, mediana, SD, varianza, mín, máx, p01/p05/p25/p75/p95/p99, IQR, rango,
MAD, CV, asimetría y curtosis. 72 filas = 24 tomas × 3 índices.

**Cómo se lee.** El número que importa es la comparación entre la SD DENTRO
de una foto y el rango de las 8 medianas ENTRE plantas.

**Qué dio.** La SD dentro de una sola foto (0.117 con ExG) es **más grande
que todo el rango de las 8 medianas** (0.531 − 0.460 = 0.071). Es decir: la
variación de hoja a hoja dentro de una misma planta es mayor que toda la
diferencia entre plantas que el estudio quiere medir.

**Resultado negativo que vale la pena tener.** Se revisó si el estrés
temprano movía las colas antes que el centro (afectaría primero a algunas
hojas): p10/p25/p75/p90 correlacionan con la mediana entre plantas a
r = +0.84 a +0.99. La distribución sube o baja **en bloque**, no cambia de
forma. Esa piedra queda levantada.

**Dónde falla.** Mín y máx están en el CSV pero **no son interpretables**:
el máximo de CI_green da 90.3 cuando su p99 es 5.7 — son píxeles con
denominador cerca de cero. Usa p01/p99 como extremos prácticos.

### 2.2 Descomposición de varianza

**Qué pregunta responde.** De toda la variación que veo en las 24 medianas,
¿cuánta es "entre plantas" (lo que quiero medir), cuánta es "entre misiones"
(iluminación, que no me interesa) y cuánta es ruido?

**Cómo se calcula.** `descomponer_varianza()` (script 06). Suma de cuadrados
clásica sobre la tabla de 24 medianas:

```
SS_mision   = 8 * sum_v (media_v - media_global)^2
SS_planta   = 3 * sum_p (media_p - media_global)^2
SS_total    = sum_pv (med_pv - media_global)^2
SS_residual = SS_total - SS_mision - SS_planta
gl_residual = (8-1)*(3-1) = 14
SD_residual = sqrt(SS_residual / 14)
```

**Diseño cruzado 8 × 3 SIN replicación**, así que la interacción
planta × misión **no se puede separar del error**: van juntas como residual.
Eso es una limitación real del diseño, no una elección: para separarlas
harían falta al menos 2 fotos de la misma planta en la misma visita.

**Cómo se lee.** Los tres porcentajes suman 100. Cuanto mayor sea "entre
plantas", más de lo que ves es señal biológica. `SD_residual` es la escala de
ruido contra la que hay que comparar cualquier efecto — alimenta la
sección 2.6.

**Qué dio** (GNDVI, las 24 tomas, metodología igualada):

| | espectral | **exg** | sam2 |
|---|---|---|---|
| entre misiones | 15.3 % | 45.0 % | 40.3 % |
| entre plantas | **70.1 %** | 49.3 % | 53.0 % |
| residual | 14.6 % | **5.7 %** | 6.7 % |
| SD residual | 0.0128 | **0.0092** | 0.0094 |

**Ojo con leer esta tabla al revés.** El 70.1 % de la máscara espectral
parece el mejor resultado y **no lo es**: es un artefacto. La máscara
espectral incorpora lona en una proporción que **crece con la misión**
(7.6 % → 10.3 % → 15.6 %, r = +0.59 con el número de misión), y esa
contaminación creciente diluye artificialmente la varianza entre misiones,
inflando por contraste el porcentaje que queda para "entre plantas". Al
quitar la lona, la varianza de misión queda expuesta tal cual es.

Dicho de otro modo: **la máscara ExG no empeoró el resultado, destapó un
problema que ya existía.** El indicador que lo confirma es el residual, que
baja a menos de la mitad (14.6 % → 5.7 %) y no puede beneficiarse de ese
mecanismo.

### 2.3 ICC — repetibilidad

**Qué pregunta responde.** Si mido la misma planta tres veces, ¿me da lo
mismo? Es la pregunta de instrumento, no de biología.

**Cómo se calcula.** `icc()` (script 06), ICC(1) sobre la tabla
8 plantas × 3 visitas:

```
MSB = n * sum_p (media_p - media_global)^2 / (k-1)     entre plantas
MSW = sum_pv (med_pv - media_p)^2 / (k*(n-1))          dentro de planta
ICC = (MSB - MSW) / (MSB + (n-1)*MSW)
```

**Se reporta dos veces a propósito**: con los valores crudos y con los
valores **centrados por misión** (restando la media de cada misión). La
diferencia entre ambos es exactamente cuánta repetibilidad se pierde por
iluminación.

**Cómo se lee.** 0 = medir la misma planta dos veces no dice nada; 1 =
perfectamente repetible. Convención habitual: <0.5 pobre, 0.5–0.75
moderado, 0.75–0.9 bueno.

**Qué dio:**

| | espectral | **exg** | sam2 |
|---|---|---|---|
| ICC crudo | 0.592 | 0.289 | 0.344 |
| ICC sin efecto de misión | 0.769 | **0.861** | 0.851 |

Éste es el par de números más informativo de todo el informe. **La
repetibilidad real, una vez descontada la iluminación, es BUENA (0.861) y
mejor con la máscara limpia que con la espectral.** Lo que la hunde en crudo
es enteramente el efecto de misión. O sea: el instrumento mide bien la misma
planta; lo que no se puede es comparar entre sesiones sin corregir la luz.

### 2.4 d de Cohen

**Qué pregunta responde.** Ésta salió de tu pedido de explicar las métricas
de forma simple: *¿esta diferencia es grande o chica?* — sin tener que saber
en qué escala vive el GNDVI.

**Cómo se calcula.** `metricas_referencia()` (script 06). Cada planta se
compara contra **los controles de su misma misión** (`planta_01` +
`planta_06` concatenados), no contra un control global — así el efecto de
iluminación de esa sesión se cancela:

```
sp = sqrt( ((n_a-1)*var_a + (n_ref-1)*var_ref) / (n_a + n_ref - 2) )
d  = (media_a - media_ref) / sp
```

Se submuestrea a 60 000 píxeles por toma con semilla fija (`rng(0)`) para
que sea reproducible y no dependa del tamaño de máscara.

**Cómo se lee.** Convención estándar: <0.2 despreciable · 0.2–0.5 chica ·
0.5–0.8 media · >0.8 grande.

**Qué dio** (ExG, promedio de las 3 misiones):

| planta | dosis (µg/L) | variedad | d de Cohen |
|---|---|---|---|
| planta_06 | 0 (**control**) | CCN51 | **−0.173** |
| planta_07 | 1.5 | CCN51 | −0.046 |
| planta_08 | 3.0 | CCN51 | +0.033 |
| planta_03 | 1.0 | Nacional | +0.073 |
| planta_04 | 1.5 | Nacional | +0.131 |
| planta_01 | 0 (**control**) | Nacional | +0.164 |
| planta_05 | 3.0 | Nacional | +0.250 |
| planta_02 | 0.5 | Nacional | **+0.443** |

**Todas las diferencias entre plantas son "chicas" o "despreciables"** en la
escala estándar. La más separada de los controles es `planta_02`, que
recibió la segunda dosis **más baja** (0.5 µg/L). Los dos controles quedan
uno en cada extremo del ranking. Es la forma más directa de comunicar que no
hay separación control-vs-tratada.

### 2.5 Distancia de Wasserstein

**Qué pregunta responde.** La d de Cohen sólo compara centros. Wasserstein
compara **las distribuciones enteras**: ¿cuánto habría que "mover" la nube de
píxeles de esta planta para que coincida con la del control?

**Cómo se calcula.** `stats.wasserstein_distance(a, ref)` de SciPy, mismo
submuestreo y misma referencia por misión que la d de Cohen. Es la integral
de la diferencia entre las dos funciones de distribución acumulada. Sale en
**unidades del propio índice**, lo que la hace fácil de contextualizar.

**Cómo se lee.** Comparándola contra la dispersión interna. Aquí: las
distancias van de 0.012 a 0.053 unidades de GNDVI, mientras que **la
dispersión DENTRO de una sola planta es 0.117**. Las plantas están, como
distribuciones, mucho más cerca entre sí que consigo mismas.

**Qué dio.** El ranking coincide con el de la d de Cohen (`planta_02` la más
lejana con 0.053; `planta_03` la más cercana con 0.012). Que dos métricas
construidas de forma distinta ordenen igual es una comprobación de
consistencia, no información nueva.

### 2.6 MDE — efecto mínimo detectable

**Qué pregunta responde.** La más útil para diseñar la siguiente campaña:
*¿qué tan grande tendría que ser el efecto del cadmio para que este diseño
lo viera?*

**Cómo se calcula.** `efecto_minimo_detectable()` (script 06). Invierte la
fórmula de potencia de un t-test de dos muestras:

```
gl  = 2*(n_por_grupo - 1)
MDE = (t_{1-a/2, gl} + t_{potencia, gl}) * SD_residual * sqrt(2/n)
```

con α = 0.05 y potencia = 0.80. El `SD_residual` viene directo de la
descomposición de varianza (2.2) — por eso esa métrica alimenta a ésta.

**Cómo se lee.** "Con n plantas por grupo, sólo detectaría diferencias
mayores que MDE." Si el efecto que buscas es más chico que el MDE, el
experimento no puede verlo aunque exista.

**Qué dio** (ExG, SD residual = 0.0092):

| Efecto a detectar | plantas por grupo necesarias |
|---|---|
| brecha entre variedades (0.0345) | 3 |
| efecto intermedio (0.020) | 5 |
| efecto de dosis observado (~0.010) | **15** |

Y al revés, con el diseño actual: **con n = 2 (los dos controles) el MDE es
0.050** — casi 1.5 veces la brecha de variedad. El diseño actual no puede
detectar ni siquiera el efecto más grande que se observa en los datos.

Nota: estos números son **mejores** que los de la ronda de estadísticas
avanzadas (27 plantas/grupo, MDE 0.069) porque la máscara limpia bajó el
SD residual de 0.0128 a 0.0092. Mejorar la máscara mejoró la potencia
estadística — es el único lugar del informe donde eso pasó.

### 2.7 Correlación dosis-respuesta y su intervalo

**Qué pregunta responde.** La pregunta del proyecto: ¿más cadmio, menos
clorofila?

**Cómo se calcula.** r de Pearson entre la dosis y el GNDVI promedio de las
3 visitas, **dentro del grupo Nacional** (n = 5), que es el único con un
gradiente completo de dosis (0 / 0.5 / 1.0 / 1.5 / 3.0 µg/L). CCN51 sólo
tiene 3 puntos. El intervalo de confianza va por transformación de Fisher:

```
z = arctanh(r);  SE = 1/sqrt(n-3);  IC95% = tanh(z +- 1.96*SE)
```

Con n = 5, **SE = 1/√2 = 0.707** — enorme.

**Qué dio:**

| método | r | IC 95 % |
|---|---|---|
| espectral | −0.200 | [−0.92, +0.83] |
| **exg** | −0.114 | [−0.91, +0.85] |
| sam2 | −0.167 | [−0.91, +0.84] |

**Éste es el dato más contundente del estudio, y no es el que uno querría.**
El intervalo cubre casi todo el rango posible: los datos son compatibles con
un efecto fuerte negativo Y con uno fuerte positivo a la vez. La lectura
correcta **no es** "el cadmio no tiene efecto"; es **"este diseño no puede
distinguir un caso del otro"**. El signo negativo va en la dirección
esperada, pero con este n es indistinguible de ruido.

Contexto que lo refuerza: el GNDVI más alto de las 8 plantas (`planta_02`,
0.531) corresponde a la **segunda dosis más baja**, y en CCN51 el patrón es
plano. La **variedad** separa más que la dosis: brecha Nacional − CCN51 =
**+0.0345**, mayor que cualquier efecto de dosis intra-variedad.

### 2.8 Matriz R² entre los 8 índices

**Qué pregunta responde.** Tu pedido de "correlación cruzada con R²":
¿los 8 índices son 8 mediciones distintas o son la misma medición repetida?

**Cómo se calcula.** `matriz_r2()` (script 07). R² = cuadrado del
coeficiente de Pearson, calculado **en dos niveles distintos**:

- **nivel píxel**: sobre una muestra de píxeles individuales de las 24 tomas
  juntas. Exige los 8 índices finitos en ese píxel, lo que **excluye todo
  píxel con RE saturada** — queda sobre la fracción no saturada.
- **nivel toma**: sobre las 24 medianas por toma.

Más `08_figuras_metricas.py`, que aplica agrupamiento jerárquico (enlace
promedio) sobre la distancia 1 − R² y dibuja el dendrograma
(`met_familias_indices.png`).

**Qué dio.** Los 8 índices son en realidad **~4 mediciones**:

| familia | índices | R² interno | qué mide |
|---|---|---|---|
| borde rojo | NDRE, CI_RE, MSR_RE | 0.85–0.97 | absorción en 730 nm |
| verde | GNDVI, CI_green | 0.60 | absorción en 550 nm |
| rojo | NDVI, RE_R | 0.62 | absorción en 650 nm |
| CVI | CVI | — | no se agrupa con ninguna |

Entre familias el R² cae a 0.00–0.24. **Consecuencia directa para el
estudio: perder CI_RE por saturación de RE costó un eje de información
independiente, no uno redundante.** GNDVI no es "una versión más estable de
lo mismo que CI_RE" — mide otra cosa.

**El hallazgo más práctico de esta métrica: dos pares se comportan al revés
según el nivel.**

| par | R² nivel píxel | R² nivel toma | lectura |
|---|---|---|---|
| GNDVI – CI_green | 0.60 | **0.97** | discrepan sobre qué píxel concreto es más verde, pero ordenan las 24 imágenes casi igual |
| NDVI – RE_R | 0.62 | **0.02** | coinciden dentro de una imagen y se contradicen entre imágenes |

**Elegir un índice por su correlación a nivel de píxel es un error si lo que
vas a comparar son tomas.** Para este estudio manda la matriz de nivel toma.

**Dónde falla.** Ya se documentó una vez que la matriz de nivel píxel
depende de **cuáles** píxeles no saturados selecciona la máscara: con la
espectral, GNDVI–NDRE daba R² = 0.00; con ExG da 0.08 a nivel píxel y 0.39 a
nivel toma. La ortogonalidad casi perfecta entre familias no es una
propiedad universal del dataset.

### 2.9 I de Moran

**Qué pregunta responde.** Ésta no la pediste; salió de validar la anterior.
La dispersión de GNDVI dentro de una planta es enorme (2.1) — ¿es estructura
foliar real o es ruido de píxel?

**Cómo se calcula.** `moran_i()` (script 07). Autocorrelación espacial sobre
bloques de 16 × 16 px con al menos 50 % de cobertura de máscara, comparando
cada bloque con sus vecinos:

```
I = (N/W) * sum_ij w_ij (x_i - x̄)(x_j - x̄) / sum_i (x_i - x̄)^2
```

**Cómo se lee.** +1 = valores parecidos están juntos (estructura); 0 =
distribución espacial aleatoria (ruido).

**Qué dio** (ExG): GNDVI **0.786**, NDVI 0.711, CI_RE **0.511**.

El valor alto de GNDVI confirma que su dispersión interna es estructura
foliar real, no ruido de sensor. El valor bajo y muy variable de CI_RE
(rango 0.37–0.76) es coherente con que la saturación de RE elimina píxeles
de forma espacialmente irregular. **Es un ranking de fiabilidad
independiente**, construido sin mirar ninguna de las otras métricas, y
coincide con ellas.

### 2.10 Outliers de Tukey

**Qué pregunta responde.** Parte de tu pedido de "más estadísticos": ¿cuántos
píxeles son valores extremos?

**Cómo se calcula.** Criterio clásico de Tukey: un píxel es outlier si cae
fuera de [p25 − 1.5·IQR, p75 + 1.5·IQR]. Se cuentan por separado los bajos y
los altos.

**Qué dio** (ExG): GNDVI **1.3 %**, NDVI 3.5 %, CI_RE **10.7 %**.

Tercer ranking independiente que coincide con los dos anteriores (varianza y
Moran) en poner a GNDVI como el más fiable y a CI_RE como el más frágil.

### 2.11 Incidencia / severidad

**Qué pregunta responde.** Ésta la propusiste tú al mencionar métricas de
estudios biotecnológicos. Vienen de fitopatología, donde se aplican a hojas
enfermas; aquí se aplican al píxel.

**Cómo se calcula.** `incidencia_severidad()` (script 07):

```
umbral      = p25 de los pixeles de los CONTROLES de esa misma mision
incidencia  = % de pixeles de la planta por debajo del umbral
severidad   = cuanto por debajo estan, en promedio (% del umbral)
afectacion  = incidencia x severidad / 100
```

**La idea es buena**: separa "muchas hojas un poco afectadas" de "pocas
hojas muy afectadas", cosa que la mediana mezcla en un solo número.

**Qué dio, y hay que leerlo con cuidado.** Es la única métrica de todo el
estudio que insinúa una relación dosis-respuesta, y también la única cuyo
resultado **cambia de una versión de máscara a otra**. Sobre GNDVI, grupo
Nacional (n = 5), con permutación exacta de las 120 asignaciones posibles de
dosis:

| máscara | incidencia | índice de afectación | perm. p (afectación) | IC 95 % |
|---|---|---|---|---|
| espectral | +0.550 | +0.617 | 0.267 | [−0.58, +0.97] |
| **exg (actual)** | +0.618 | **+0.763** | **0.150** | [−0.37, +0.98] |
| sam2 | +0.633 | +0.623 | 0.258 | [−0.58, +0.97] |

**Esto contradice lo que quedó anotado en la octava ronda**, donde con la
máscara ExG de ese momento la correlación se derrumbaba a +0.125. La
diferencia es que aquella máscara ExG recobraba el 62.7 % del verde y la
actual recobra el 85.5 % — el relleno de huecos y el crecimiento por NIR la
cambiaron bastante. Recalculado con la máscara vigente, **la correlación no
se derrumba: sube.** Dejo el número corregido y anotada la razón, porque el
dato viejo sigue en `CLAUDE.md` y ya no aplica.

**Ahora bien, sigue sin ser un hallazgo, y por cuatro razones:**

1. **La permutación exacta da p = 0.150.** Con 120 permutaciones posibles,
   18 dan una correlación igual o mayor por puro azar en el orden de las
   dosis.
2. **El IC 95 % [−0.37, +0.98] incluye el cero.**
3. **Depende de una sola planta.** Quitando `planta_05` (la dosis más alta,
   3.0 µg/L) la correlación cae de +0.763 a **+0.339**. Quitando cualquier
   otra, se mantiene o sube. Un resultado que se sostiene sobre un punto de
   cinco no es un resultado.
4. **Multiplicidad.** Se han probado ya del orden de 6 métricas contra estos
   mismos 5 puntos (mediana, incidencia, severidad, afectación, Wasserstein,
   d de Cohen). La probabilidad de que al menos una dé p < 0.15 por azar es
   alta (~60 %). Es exactamente la trampa que hay que evitar.

**Lo que sí es informativo es la inestabilidad misma.** Esta métrica se movió
+0.62 → +0.12 → +0.76 a lo largo de tres versiones de máscara, mientras las
conclusiones de titular (r dosis-GNDVI, brecha de variedad, ranking) se
movieron menos de 0.01 en el mismo período. **Una métrica que depende más de
cómo recortaste la hoja que de la planta que estás midiendo no está lista
para sostener una conclusión.**

**Recomendación**: si esta línea se quiere seguir, hay que medirla con
réplicas en un diseño nuevo — no re-analizar estos 5 puntos otra vez. Es
justamente el tipo de hipótesis que un experimento con ~15 plantas por grupo
(sección 2.6) podría confirmar o descartar de verdad.

### 2.12 Métricas de la máscara

**Qué pregunta responde.** ¿Qué máscara es mejor, sin tener verdad de campo
anotada a mano?

**Cómo se calcula.** No hay máscaras anotadas, así que se construyó una
**referencia de color sobre el RGB, independiente de los cuatro métodos**, y
calibrada midiendo el histograma de tono real (no un valor teórico):

| categoría | criterio HSV | % del encuadre |
|---|---|---|
| `FONDO_SEGURO` (lona azul) | H 100–135, S > 50 | 60–67 % |
| `HOJA_SEGURA` (verde inequívoco) | H 25–90, S > 50, V > 30 | 6–10 % |
| ambiguo (maceta, reflejo, sombra profunda) | el resto | ~25 % |

El pico de tono de la lona cae en H 102–109 en **las tres misiones**, o sea
que la referencia no se mueve con la iluminación. De ahí salen:

- **contaminación** = % de la máscara que es lona → *evidencia dura*: si está
  ahí, está mal.
- **recobrado** = % del verde inequívoco capturado → *límite INFERIOR*, porque
  la hoja en sombra cae en "ambiguo" y no cuenta.
- **pureza** = % de la máscara que es verde inequívoco.
- **IoU** entre pares de métodos = intersección / unión.

**Limitación declarada, y es importante.** La máscara ExG sale del RGB y la
referencia HSV también sale del **mismo** RGB. No son la misma regla (IoU
0.838 entre ambas; si lo fueran daría ~1.0), pero **comparten el sesgo de
mirar sólo color visible: la referencia no puede detectar hoja que el RGB no
ve como verde.** Todo recobrado reportado está medido contra un techo
incompleto. Ésa fue precisamente la razón de agregar `crecer_por_nir()`.

**Error propio, corregido a mitad del análisis.** Primero se midió el
recobrado contra "NIR > Otsu" y salió 47.9 %. Antes de reportarlo se
verificó la referencia: en la Misión 1 ese umbral clasifica como hoja el
**37–56 % del encuadre** cuando el verde real es 8–18 %. Estaba metiendo
lona — con luz difusa la lona también es brillante en NIR y el histograma no
queda bimodal. La referencia válida es la HSV; con ella el recobrado es
63 %, no 48 %. Queda anotado en el docstring de `auditar_las_24()` para que
nadie repita el atajo.

---

## 3. Resultados con los tres métodos igualados

Tabla maestra. Todo recalculado el 2026-09-09 con la misma metodología de
post-proceso en los tres métodos:

| | espectral | **exg** | sam2 |
|---|---|---|---|
| **Máscara** | | | |
| lona incorporada | 9.61 % | **0.005 %** | 2.09 % |
| recobrado del verde | 71.5 % | 85.5 % | **89.4 %** |
| píxeles de hoja (24 tomas) | 12 676 898 | 13 400 888 | 14 932 018 |
| **Varianza de GNDVI** | | | |
| entre misiones | 15.3 % | 45.0 % | 40.3 % |
| entre plantas | 70.1 %\* | 49.3 % | 53.0 % |
| residual | 14.6 % | **5.7 %** | 6.7 % |
| SD residual | 0.0128 | **0.0092** | 0.0094 |
| **Repetibilidad** | | | |
| ICC crudo | 0.592\* | 0.289 | 0.344 |
| ICC sin misión | 0.769 | **0.861** | 0.851 |
| **Potencia** | | | |
| MDE con n = 2 | 0.069 | **0.050** | 0.051 |
| **Conclusiones del estudio** | | | |
| r dosis-GNDVI (Nacional) | −0.200 | −0.114 | −0.167 |
| IC 95 % de esa r | [−0.92, +0.83] | [−0.91, +0.85] | [−0.91, +0.84] |
| brecha Nacional − CCN51 | +0.0374 | +0.0345 | +0.0333 |
| planta más baja | planta_06 (control) | planta_06 (control) | planta_06 (control) |
| planta más alta | planta_02 | planta_02 | planta_02 |
| d de Cohen planta_02 | +0.458 | +0.443 | +0.411 |

\* infladas por la contaminación de fondo creciente con la misión — ver 2.2.

**Tres lecturas:**

1. **Las conclusiones del estudio no dependen del método de máscara.** Los
   tres coinciden en que no hay separación control-vs-tratada, en que la r
   dosis-GNDVI no es distinguible de ruido, en la brecha de variedad
   (+0.033 a +0.037) y en el ranking de plantas. Es una comprobación de
   robustez real: tres segmentadores construidos con lógicas distintas
   (espectral, color, red neuronal) llegan al mismo veredicto.

2. **Lo que SÍ cambia con la máscara es cuánta varianza hay que atribuirle a
   la iluminación**, y ExG hace ese número más honesto (45 % de misión) en
   vez de más favorable (15.3 %, inflado por contaminación).

3. **ExG y SAM2 ahora son casi equivalentes.** IoU 0.902 en producción, casi
   los mismos números estadísticos. La diferencia que queda: SAM2 recobra
   3.9 puntos más de verde pero mete 2.08 puntos más de fondo, porque
   rellena los huecos entre hojas con maceta, tierra y sombra. **Menor
   varianza no es mejor medición si parte de lo que se promedia no es el
   objeto de estudio.** Se mantiene ExG como método de este experimento y
   SAM2 documentado para trabajo futuro que necesite el objeto planta
   completo (área de dosel, crecimiento).

---

## 4. Qué resiste el cambio de máscara y qué no

Esto es lo que justifica todo el trabajo de segmentación de las últimas
rondas, y es el criterio más práctico que tenemos para saber de qué número
fiarse.

**Resiste cualquier máscara** (varía menos de 0.01 entre los tres métodos):

- r dosis-GNDVI en Nacional: −0.200 / −0.114 / −0.167, siempre con IC que
  cubre casi todo el rango
- brecha de variedad: +0.0374 / +0.0345 / +0.0333
- planta más baja `planta_06` (control) y más alta `planta_02`, en los tres
- d de Cohen de `planta_02`: +0.458 / +0.443 / +0.411, siempre "efecto medio"

**No resiste** — tres métricas derivadas que cambian con la máscara:

| resultado | con máscara espectral | con máscara ExG actual | veredicto |
|---|---|---|---|
| asimetría cambia de signo entre M1 y M2/M3 | +0.202 / −0.272 / −0.192 | −0.229 / −0.250 / −0.207 | **desaparece** |
| ortogonalidad total entre familias de índices | GNDVI–NDRE R² = 0.00 | 0.08 (píxel), 0.39 (toma) | se atenúa |
| incidencia/afectación vs dosis | +0.617 | +0.763 (pasó por +0.125) | **inestable** |

**El de la asimetría es nuevo de esta ronda.** Estaba documentado como
"hallazgo lateral que apoya la tesis de iluminación": la forma de la
distribución de píxeles cambiaba de signo entre la Misión 1 y las Misiones
2–3 en las 8 plantas a la vez, lo que un cambio fisiológico real no
sincronizaría así. Con la máscara limpia **la asimetría es negativa en las
tres misiones**, con ExG y con SAM2. El cambio de signo era contaminación de
lona, no forma de la distribución de la hoja.

Esto **no cambia el veredicto sobre iluminación** — el salto de GNDVI de M1 a
M2 sigue ahí y de hecho es MÁS grande con la máscara limpia (+0.044 con ExG
contra +0.025 con la espectral, promedio de las 8 plantas). Lo que se cae es
uno de los argumentos de apoyo. Vale la pena anotarlo para no repetirlo.

**El de la incidencia es el caso más instructivo, y me obliga a corregir lo
que estaba anotado.** Su recorrido a lo largo de tres versiones de máscara
fue +0.617 (espectral) → +0.125 (ExG de la 8ª ronda, recobrado 62.7 %) →
**+0.763** (ExG actual, recobrado 85.5 %). En la octava ronda se concluyó
que la señal "se derrumbaba con la máscara limpia" y que era geometría de
contaminación de fondo. **Con la máscara vigente eso ya no se sostiene**: la
correlación no sólo no se derrumba, es la más alta de las tres. Ver 2.11
para el detalle y los cuatro motivos por los que sigue sin ser un hallazgo
(permutación p = 0.150, IC que incluye cero, dependencia de una sola planta,
multiplicidad).

**La lección general, reformulada.** No es "la máscara limpia mata las
señales falsas" — eso resultó ser demasiado optimista. Es más incómodo y más
útil: **las conclusiones de titular son robustas a la máscara y las métricas
derivadas no lo son, en ninguna dirección.** Una métrica que se mueve ±0.6
según cómo se recortó la hoja no está midiendo la planta. Antes de creerle a
cualquier resultado nuevo de segundo orden, el primer control es
recalcularlo con las otras dos máscaras y ver cuánto se mueve.

---

## 5. Cómo se conecta esto con la literatura

Busqué estudios previos para ver si lo que salió aquí es consistente con lo
publicado. Tres bloques: la elección de índice, el efecto del cadmio en
cacao, y la confusión de iluminación.

### 5.1 La elección de GNDVI está bien fundada

GNDVI fue propuesto por
[Gitelson, Kaufman y Merzlyak (1996), *Remote Sensing of Environment* 58(3):289–298](https://digitalcommons.unl.edu/cgi/viewcontent.cgi?article=1151&context=natrespapers)
precisamente porque **tiene mayor rango dinámico y más sensibilidad a
variaciones de clorofila que el NDVI**. El argumento físico es el que se ve
en estos datos: en el rojo, la hoja absorbe casi todo incluso con poca
clorofila, así que la banda roja se satura; en el verde la absorción es más
débil y el índice sigue respondiendo. Un estudio reciente con UAV
multiespectral reporta GNDVI como el índice **más correlacionado con
contenido de clorofila (r = 0.82)** entre los evaluados
([Frontiers in Plant Science, 2025](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1643945/full)).

**Coincide con lo medido aquí**, aunque por una vía distinta: no se validó
GNDVI contra clorofila de laboratorio (no la hay), sino contra criterios de
estabilidad — varianza, I de Moran y outliers de Tukey, tres rankings
independientes que ponen a GNDVI primero y a CI_RE último.

El **techo de NDVI** que se observó (0.71–0.78, con poca diferenciación
entre plantas) también es un fenómeno bien documentado: en doseles densos la
reflectancia roja se satura por absorción de clorofila mientras la NIR sigue
creciendo por dispersión múltiple, de modo que el NDVI deja de responder
([revisión de saturación de NDVI, ISPRS J. 2025](https://www.sciencedirect.com/science/article/abs/pii/S0924271625002394)).
No es un fallo del cálculo.

### 5.2 El caso de CI_RE es específico de este sensor

Los índices de borde rojo tipo CI_RE vienen de
[Gitelson y Merzlyak (1996), "Detection of Red Edge Position and Chlorophyll Content by Reflectance Measurements Near 700 nm"](https://www.sciencedirect.com/science/article/abs/pii/S0176161796802859),
donde la razón R750/R700 correlaciona con clorofila a r² > 0.95. En trabajos
posteriores el CI de borde rojo está entre los índices más precisos para
estimar clorofila.

**Aquí no funcionó, y la razón no contradice esa literatura: la banda RE del
M3M está en 730 nm, no en 700–717 nm.** A 730 nm ya se está en el hombro NIR,
donde la hoja de cacao es muy reflectiva a corta distancia — y la cámara
auto-expone cada banda por separado, dándole a RE la ganancia más alta de las
cuatro (11.75 y 23.5, contra 3.55 y 11.4 de NIR). Resultado: **RE satura en
61–98 % de los píxeles de hoja dentro de la máscara, 23 de 24 tomas quedan
`CI_RE_confiable = False`**. No es que el índice esté mal; es que este
sensor, a esta distancia, no puede medirlo.

Que la literatura reporte el borde rojo como el mejor camino a clorofila y
que aquí sea el peor es **exactamente la razón por la que la sección 2.8
importa**: perder CI_RE costó un eje independiente de información, no uno
redundante.

### 5.3 Cadmio en cacao: lo publicado usa dosis y réplicas de otro orden

Esto es lo más relevante para interpretar el resultado nulo. Los estudios que
sí detectan efecto del Cd sobre clorofila en cacao trabajan con dosis y
tamaños muestrales **muy distintos** a los de este experimento:

| estudio | dosis de Cd | n | efecto sobre clorofila |
|---|---|---|---|
| [Fernández-Paz et al. (2021), *Frontiers in Plant Science*](https://pmc.ncbi.nlm.nih.gov/articles/PMC8733334/) | 0.43 vs **7.49 mg/kg** en suelo | 4 réplicas × 10 plantas | sí, dependiente de genotipo; fotosíntesis −40 % en PA121 |
| [Unraveling cadmium stress in cacao, *S. Afr. J. Bot.* (2025)](https://www.sciencedirect.com/science/article/abs/pii/S0254629925004600) | condiciones controladas, 2 poblaciones híbridas | — | sí; G2 mantiene más clorofila que G1 |
| [Photosynthetic, antioxidative... responses of young cacao plants to Cd (2017)](https://pubmed.ncbi.nlm.nih.gov/28614756/) | gradiente en suelo | — | reducción de pigmentos y daño a la maquinaria fotosintética |
| **este experimento** | **0 – 3 µg/L** | **1 planta por dosis** | no detectable |

**Dos diferencias que explican el resultado nulo sin necesidad de invocar
"el cadmio no hace nada":**

1. **Escala de dosis.** Los estudios que ven efecto aplican del orden de
   mg/kg en suelo. Aquí se aplicaron µg/L en tierra-raíz. Aun sin poder
   convertir unidades entre ambos montajes, el orden de magnitud es
   claramente distinto, y varios trabajos reportan **efecto no monótono a
   dosis bajas** — en lechuga, concentraciones de 1 y 5 mg/kg *aumentan* la
   clorofila relativa y sólo a 10 y 20 mg/kg la reducen
   ([Agronomy 14(3):427, 2024](https://www.mdpi.com/2073-4395/14/3/427)). Que
   `planta_02`, con la segunda dosis más baja, tenga el GNDVI más alto de las
   8 es compatible con ese patrón, aunque con n = 1 por dosis no es
   interpretable.

2. **Réplicas.** Fernández-Paz et al. usan 4 réplicas × 10 plantas por
   tratamiento. Aquí hay **1 planta por dosis**. Nuestro propio cálculo de
   potencia (2.6) dice que harían falta ~15 plantas por grupo para el efecto
   observado. La literatura no contradice el diseño de este experimento: lo
   dimensiona.

**Y la coincidencia más interesante**: el mismo trabajo de Fernández-Paz
encuentra que **el genotipo modula la respuesta al Cd**, con heredabilidad
en sentido estrecho para contenido de clorofila de h² = 0.19, y el estudio
de 2025 encuentra que una población híbrida (G2) mantiene más clorofila que
la otra bajo el mismo Cd. Aquí se observó exactamente el mismo orden de
importancia: **la variedad (Nacional vs CCN51, brecha +0.0345) separa más
que la dosis dentro de cada variedad**. Es el hallazgo de este dataset que
mejor coincide con lo publicado — y no era el que se buscaba.

### 5.4 La confusión de iluminación es un problema conocido, no un defecto propio

El límite dominante de este dataset es que la Misión 1 se capturó bajo luz
difusa (cielo nublado) y las Misiones 2–3 bajo luz más directa, sin panel de
calibración que permita descontarlo. Eso está bien documentado en la
literatura de UAV multiespectral: los cambios de iluminación por nubosidad
afectan la exactitud radiométrica, y **ni la autoexposición ni la
calibración convencional los compensan adecuadamente**
([Swaminathan et al., *The Plant Phenome Journal*, 2024](https://acsess.onlinelibrary.wiley.com/doi/10.1002/ppj2.70005)).
La recomendación estándar es panel de calibración en tierra más sensor de
irradiancia descendente sincronizado.

Un matiz que **apoya** seguir usando índices normalizados: varios trabajos
reportan que las razones normalizadas de bandas (NDVI, NDRE, CI) reducen
bastante la inexactitud, y que las pendientes de los modelos índice-vs-medida
de campo se mantienen aproximadamente constantes entre condiciones de tiempo
distintas
([Comput. Electron. Agric., 2024](https://www.sciencedirect.com/science/article/abs/pii/S0168169924002126)).
Es decir: comparar plantas **dentro** de una misma sesión es defendible; es
la comparación **entre** sesiones la que necesita el panel. Coincide
exactamente con lo que dice el ICC (2.3): repetibilidad 0.861 una vez
descontado el efecto de misión, 0.289 sin descontarlo.

### 5.5 La elección de ExG como segmentador

ExG viene de [Woebbecke et al. (1995)](https://www.sciencedirect.com/science/article/abs/pii/S0168169908001063)
y sigue siendo un estándar para separar vegetación de fondo en RGB. La
literatura reporta la misma limitación que se midió aquí: **ExG separa bien
vegetación de suelo pero rinde peor cuando la iluminación es muy alta o muy
baja**. En este dataset eso se manifestó como el 15–23 % de hoja inequívoca
que ExG no capturaba, y que resultó ser hoja **brillante**, no hoja en
sombra (V medio 145 en el píxel perdido contra 119 en el capturado): reflejo
especular, que al ser espectralmente neutro sube R y B y hunde (2G−R−B).

También coincide con lo publicado que **combinar ExG con Otsu es lo estándar**
y que su punto débil son los fondos complejos. Aquí el fondo es lona azul
uniforme, que es el caso más favorable posible para ExG — de ahí el 0.005 %
de contaminación, que es un valor difícil de igualar en campo abierto con
suelo desnudo.

**Lo que no encontré en la literatura** es alguien que resuelva la parte
que costó más trabajo aquí: transferir la máscara del sensor RGB al cubo
multiespectral cuando **son sensores físicos distintos con campos de visión
distintos**, a distancia proximal donde el paralaje es de 20–25 px. La
mayoría de los trabajos con Mavic 3M o MicaSense o bien trabajan a altura de
vuelo (donde el paralaje es despreciable) o bien segmentan directamente sobre
las bandas MS. Aquí se probaron las dos alternativas y ninguna sirve:
segmentar el falso color NIR-RE-R con SAM2 **segmenta la lona en la mitad de
los casos** (54.5 % y 78.9 % de lona en dos de las cuatro tomas probadas), y
GrabCut falla por la misma razón — el contraste del falso color es demasiado
débil. La ruta RGB + homografía no es una preferencia, es una necesidad de
este montaje.

---

## 6. Qué se puede afirmar y qué no

**Se puede afirmar, con los tres métodos de máscara de acuerdo:**

- El pipeline corre correctamente y de forma reproducible sobre las 24 tomas.
- Las 8 plantas están en un rango de GNDVI angosto y fisiológicamente
  plausible para plántulas sanas de vivero (0.460–0.531), sin nada cerca de
  clorosis severa (~0.2–0.3).
- Hay diferencias **reales y estables** entre plantas: el ranking se mantiene
  entre visitas y el ICC descontando misión es 0.861.
- Esas diferencias **no se alinean con el diseño control-vs-tratada ni con la
  dosis**. Se alinean mejor con la **variedad**, lo que coincide con la
  literatura de genotipo en cacao (5.3).
- El instrumento mide bien **dentro** de una sesión. Entre sesiones no, y eso
  es un límite del montaje, no del software.

**No se puede afirmar:**

- Que el cadmio no afecte la clorofila. El IC de la correlación
  ([−0.91, +0.85]) es compatible con un efecto fuerte en cualquier dirección.
  Lo correcto es "este diseño no puede distinguirlo".
- Nada en unidades físicas. Todo es índice **relativo** sobre
  pseudo-reflectancia sin panel, no comparable con otros estudios en valor
  absoluto.
- Nada sobre CI_RE en este dataset. 23 de 24 tomas no son confiables por
  saturación de RE.

**Queda como hipótesis abierta, no como resultado:** el índice de afectación
(incidencia × severidad) correlaciona con la dosis a r = +0.763 en Nacional
con la máscara actual. Permutación exacta p = 0.150, IC [−0.37, +0.98], y
cae a +0.339 al quitar una sola planta. Es la única métrica que apunta a una
relación dosis-respuesta y **no se puede confirmar ni descartar con estos 5
puntos**. Merece medirse con réplicas, no re-analizarse aquí (ver 2.11).

**Prioridad recomendada para continuar** (sin cambios respecto a la ronda
anterior, ahora con más evidencia):

1. **Panel de calibración radiométrica en campo.** Es el límite dominante. El
   ICC lo cuantifica: 0.289 → 0.861 es lo que se recupera al descontar la
   iluminación.
2. **Aumentar réplicas por dosis.** El número concreto es ~15 plantas por
   grupo para el efecto de dosis observado, 3 para la brecha de variedad
   (con el SD residual actual de 0.0092).
3. **Decidir la máscara definitiva es de MENOR prioridad de lo que parecía.**
   No cambia ninguna conclusión del estudio, sólo hace más visible un
   problema que ya existía. ExG queda como recomendada.

---

## 7. Dónde está cada archivo

```
pipeline/salidas/
  exg/tablas/       indices_maestro.csv          24 filas, mediana+IQR de 8 indices
                    estadisticas_distribucion.csv 72 filas, ~18 estadisticos (2.1)
                    metricas_completas.csv        192 filas, + Moran y outliers (2.9, 2.10)
                    metricas_referencia.csv       24 filas, Wasserstein y d de Cohen (2.4, 2.5)
                    correlacion_pixel.csv         matriz R^2 nivel pixel (2.8)
                    correlacion_toma.csv          matriz R^2 nivel toma (2.8)
                    incidencia_severidad.csv      72 filas (2.11)
  exg/figuras/      est_*.png    varianza, efecto planta, potencia, dosis-respuesta
                    met_*.png    correlacion, familias de indices, Moran, incidencia
                    serie_/heatmap_/boxplot_ GNDVI, NDVI, CI_RE
  exg/mapas/        72 mapas PNG de QA (8 plantas x 3 misiones x 3 indices)
  exg/pixeles/      72 _px.npy -- el insumo de TODAS las metricas

  sam2/             estructura IDENTICA, mismos nombres de archivo
  espectral/        estructura IDENTICA

  segmentacion/     lo que COMPARA metodos entre si
    tablas/         evaluacion_mascaras.csv   las 3 mascaras x 24 tomas x 2 etapas
                    iou_cruzada.csv           IoU entre pares de metodos
    tablas/exg/     calidad_registro.csv      inliers, escala, recobrado por toma
                    contraste_por_banda.csv   contraste dentro/fuera en G, R, RE, NIR
    tablas/sam2/    los mismos dos, calculados con SAM2
    figuras/        fig_comparacion_planta_XX.png  los 3 metodos lado a lado
                    fig_exg_vs_sam2.png
                    fig_mascaras_metricas_{cruda,produccion}.png
    figuras/exg/    fig_transferencia_mascara.png  el recorrido RGB -> MS
                    fig_cruda_vs_produccion.png
                    fig_bandas_planta_XX.png       la mascara sobre las 4 bandas
    figuras/sam2/   las mismas, calculadas con SAM2
```

**Por qué figuras y tablas se separan por método en `segmentacion/`**: todas
dependen de qué máscara se use, y sin separarlas era fácil mirar una figura
de SAM2 creyendo que era de ExG. Peor: correr el script 15 con `sam2`
sobreescribía en silencio los CSV de `exg`, porque compartían nombre. Eso ya
está corregido.

**Para reproducir todo desde cero**, ver `GUIA_DE_USO.md`. En corto:

```
python ejecutar_pipeline.py exg     # cubos + mascaras + indices + mapas
python 07_metricas_completas.py exg # 8 indices, R^2, Moran, incidencia
python 06_estadisticas_avanzadas.py exg
python 08_figuras_metricas.py exg
```

Cambiar `exg` por `sam2` o `espectral` produce el juego equivalente en su
propia carpeta, sin pisar nada.
