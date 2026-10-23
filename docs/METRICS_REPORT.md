# How each metric is computed and what it gave

**Internal working document.** It is not the deliverable for the project
director (that was the Spanish technical presentation of 2026-08-18, kept
in the git history). It is meant for reviewing the calculation metric by
metric, seeing where each number comes from, and deciding which ones to
keep using.

Written on 2026-09-09 (translated to English on 2026-10-15) · 24 captures
(8 plants × 3 missions) · the three mask methods with matched methodology.
It covers the leaf-index metrics (scripts 06, 07, 08, 12). The colour and
GNDVI **severity** metrics (scripts 19-22) are described in the README and
in [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md), rounds 17-22. The numbers
below were re-checked against the clean re-run of 2026-10-15; see
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

## 0. Where each metric came from

None of these metrics was chosen in isolation. Each one answers something
asked in a specific round. The table maps the question to what was
implemented:

| What was asked | Metric that came out of it | Script | Section |
|---|---|---|---|
| "maybe the median is not showing us anything" | ~18 distribution statistics per capture | 06 | 2.1 |
| "what really separates the plants?" | variance decomposition (mission / plant / residual) | 06 | 2.2 |
| "is measuring the same plant repeatable?" | ICC(1), raw and without the mission effect | 06 | 2.3 |
| "explain the metrics simply" | Cohen's d | 06 | 2.4 |
| same, comparing whole distributions | Wasserstein distance | 06 | 2.5 |
| "how many plants would we need?" | MDE / statistical power | 06 | 2.6 |
| dose-chlorophyll relationship (the goal of the project) | Pearson's r + Fisher CI | 06 | 2.7 |
| "cross-correlation with R² between indices" | R² matrix, at pixel level AND capture level | 07 | 2.8 |
| "more statistics: max, min, variance, outliers" | range, p01–p99, Tukey outliers | 07 | 2.10 |
| "metrics from biotechnology studies" (incidence/severity) | incidence, severity, affectation index | 07 | 2.11 |
| — (came up when validating the spread) | Moran's I (spatial autocorrelation) | 07 | 2.9 |
| "let's fix the segmentation technique" | contamination, recall, purity, IoU, confusion matrix | 12 | 2.12 |

---

## 1. Before the metrics: which numbers are being averaged

This part matters because **all the metrics of section 2 operate on the
same input**: a vector of index values, one value per leaf pixel. If that
vector is badly built, no metric can fix it. In fact, three derived
metrics change value — one even changes sign — depending on which mask is
used, while the headline conclusions do not move. That is section 4.

### 1.1 From raw sensor to pseudo-reflectance

Each band of the Mavic 3M delivers a 16-bit TIFF. The chain, in
`01_preprocessing.py`:

```
raw DN (0-65535)
  |  if DN >= 60000  ->  NaN         (saturation; see Problem B in DEVELOPMENT_LOG.md)
  |  - 3200                          (black level, measured in the metadata)
  |  / (SensorGain x ExposureTime)   (read from the XMP of that band)
  |  / Irradiance                    (the drone's light sensor, from the XMP)
  v
RELATIVE pseudo-reflectance
```

It is **relative, not absolute**: there was no calibration panel on any
visit. The values are comparable between plants of the same session, and
between sessions only as far as the irradiance sensor is reliable — which
under the roof of the setup it is not entirely. That is the illumination
confounding that reappears in almost every metric below.

The 4 bands are co-registered with each other (band → NIR) by ECC +
homography, with the transformation computed only on the central 60% of
the image so that the background, which has more texture than the leaves,
does not dominate the fit.

### 1.2 The 8 indices

Computed by `compute_indices()` in `02_mask_and_indices.py`, all on the
already corrected cube:

| Index | Formula | Measures |
|---|---|---|
| **GNDVI** | (NIR − G) / (NIR + G) | absorption in the green — **the main index of this study** |
| CI_green | NIR / G − 1 | same, not normalized |
| NDVI | (NIR − R) / (NIR + R) | absorption in the red |
| RE_R | RE / R | same, via the red edge |
| **CI_RE** | NIR / RE − 1 | absorption at 730 nm — in theory the most tied to chlorophyll |
| NDRE | (NIR − RE) / (NIR + RE) | same, normalized |
| MSR_RE | (NIR/RE − 1) / (√(NIR/RE) + 1) | same, linearized |
| CVI | NIR · R / G² | canopy chlorophyll index |

There is no MCARI nor TCARI/OSAVI: the M3M has no band near 700 nm.

**Warning about the RE band of this sensor**: it is centred at
**730 ± 16 nm**, not at 705–717 nm like MicaSense and most of the
red-edge literature. No published calibration curve is transferable
without refitting its own coefficients. This comes back in section 5.

### 1.3 The mask: which pixels enter the average

Three methods available, **all with the same methodology since
2026-09-09**:

| | segmenter | what it does |
|---|---|---|
| `spectral` | triple Otsu on NDVI ∧ GNDVI ∧ CI_RE, on the MS cube | historical method |
| `exg` | (2G−R−B)/(R+G+B) + Otsu, on the RGB photo | **the method of this experiment** |
| `sam2` | SAM2 with a box derived from ExG, on the RGB photo | prompt-based model, for future work |

The last two segment on the RGB (where blue tarp and green leaf separate
trivially) and **transfer the mask to the MS cube by a SIFT + RANSAC
homography**, estimated per image. It is not a pixel shift: the dominant
component is the **scale** (1.52–2.05), because the two sensors have
different fields of view — the MS frame covers ~84% of the RGB width. A
pure shift would never align them.

After segmenting, **the two RGB methods go through the same
post-processing chain** (`mask_from_rgb()` in `11_rgb_mask.py`):

```
segmenter mask
  |  fill_leaf_holes()           enclosed hole -> filled ONLY if <2 % of
  |                              its pixels are tarp blue
  |                              (vein/reflection = leaf; gap between leaves = tarp)
  |  grow_by_nir()               grows towards neighbours bright in NIR, with a
  |                              DOUBLE veto: not tarp (H 100-135, S>50) and not
  |                              pot ((S<50 & V<110) | (H<25 & S>50))
  |  7 px erosion                margin that absorbs the residual parallax
  |  adaptive_shadow_filter()    median - 2.5*MAD of the NIR (not a fixed percentile)
  |  specular filter p99.5       discards point-like glare
  v
PRODUCTION mask -- the one that enters the index computation
```

The order matters: **grow BEFORE the shadow filter**. The other way round
returns pixels the filter had already discarded as dark, which empties
the filter of meaning (a real 85.5% against an apparent 89.2%).

**How good each mask is** (24 captures, production stage, measured against
an HSV colour reference built on the RGB and independent of the three
segmenters):

| method | % of frame | tarp inside | recall of the unambiguous green |
|---|---|---|---|
| spectral | 10.48% | **9.61%** | 71.5% |
| **exg** | 11.09% | **0.005%** | **85.5%** |
| sam2 | 12.35% | 2.09% | 89.4% |

With matched methodology **ExG and SAM2 almost converge**: IoU 0.902 in
production, against 0.737 when the raw segmenters were compared. NIR
growth gives ExG the coverage that only SAM2 used to have, **without** its
2.09% of incorporated background. The argument in favour of ExG is
stronger now than when it was chosen.

---

## 2. The metrics, one by one

Format for each one: what question it answers · how it is computed · how
to read it · what it gave · where it fails.

### 2.1 Descriptive statistics of the distribution

**What question it answers.** The literal one: *is the median hiding
something?* Each capture has ~560,000 leaf pixels and until that round
they were summarized into a single number.

**How it is computed.** `distribution_table()` (script 06) and
`describe()` (script 07) go through the full pixel vector of each capture
and compute mean, median, SD, variance, min, max, p01/p05/p25/p75/p95/p99,
IQR, range, MAD, CV, skewness and kurtosis. 72 rows = 24 captures × 3
indices.

**How to read it.** The number that matters is the comparison between the
SD WITHIN a photo and the range of the 8 medians BETWEEN plants.

**What it gave.** The SD within a single photo (0.117 with ExG) is
**larger than the whole range of the 8 medians** (0.531 − 0.460 = 0.071).
That is: the leaf-to-leaf variation within the same plant is larger than
the whole difference between plants that the study wants to measure.

**A negative result worth having.** It was checked whether early stress
moved the tails before the centre (it would affect some leaves first):
p10/p25/p75/p90 correlate with the median across plants at r = +0.84 to
+0.99. The distribution rises or falls **as a block**, it does not change
shape. That stone has been turned.

**Where it fails.** Min and max are in the CSV but **are not
interpretable**: the maximum of CI_green is 90.3 when its p99 is 5.7 —
they are pixels with a denominator near zero. Use p01/p99 as practical
extremes.

### 2.2 Variance decomposition

**What question it answers.** Of all the variation seen in the 24
medians, how much is "between plants" (what we want to measure), how much
"between missions" (illumination, not of interest) and how much is noise?

**How it is computed.** `decompose_variance()` (script 06). Classical sum
of squares on the table of 24 medians:

```
SS_mission  = 8 * sum_v (mean_v - grand_mean)^2
SS_plant    = 3 * sum_p (mean_p - grand_mean)^2
SS_total    = sum_pv (med_pv - grand_mean)^2
SS_residual = SS_total - SS_mission - SS_plant
df_residual = (8-1)*(3-1) = 14
SD_residual = sqrt(SS_residual / 14)
```

**Crossed 8 × 3 design WITHOUT replication**, so the plant × mission
interaction **cannot be separated from the error**: they go together as
residual. That is a real limitation of the design, not a choice:
separating them would need at least 2 photos of the same plant on the
same visit.

**How to read it.** The three percentages add up to 100. The larger
"between plants", the more of what is seen is biological signal.
`SD_residual` is the noise scale against which any effect has to be
compared — it feeds section 2.6.

**What it gave** (GNDVI, the 24 captures, matched methodology):

| | spectral | **exg** | sam2 |
|---|---|---|---|
| between missions | 15.3% | 45.0% | 40.3% |
| between plants | **70.1%** | 49.3% | 53.0% |
| residual | 14.6% | **5.7%** | 6.7% |
| residual SD | 0.0128 | **0.0092** | 0.0094 |

**Careful not to read this table backwards.** The 70.1% of the spectral
mask looks like the best result and **it is not**: it is an artefact. The
spectral mask brings in tarp in a proportion that **grows with the
mission** (7.6% → 10.3% → 15.6%, r = +0.59 with the mission number), and
that growing contamination artificially dilutes the variance between
missions, inflating by contrast the percentage left for "between plants".
When the tarp is removed, the mission variance is exposed as it is.

In other words: **the ExG mask did not make the result worse, it uncovered
a problem that already existed.** The indicator that confirms it is the
residual, which falls to less than half (14.6% → 5.7%) and cannot benefit
from that mechanism.

### 2.3 ICC — repeatability

**What question it answers.** If I measure the same plant three times, do
I get the same? It is the instrument question, not the biology one.

**How it is computed.** `icc()` (script 06), ICC(1) on the table of 8
plants × 3 visits:

```
MSB = n * sum_p (mean_p - grand_mean)^2 / (k-1)     between plants
MSW = sum_pv (med_pv - mean_p)^2 / (k*(n-1))        within plant
ICC = (MSB - MSW) / (MSB + (n-1)*MSW)
```

**It is reported twice on purpose**: with the raw values and with the
values **centred by mission** (subtracting the mean of each mission). The
difference between both is exactly how much repeatability is lost to
illumination.

**How to read it.** 0 = measuring the same plant twice says nothing; 1 =
perfectly repeatable. Usual convention: <0.5 poor, 0.5–0.75 moderate,
0.75–0.9 good.

**What it gave:**

| | spectral | **exg** | sam2 |
|---|---|---|---|
| raw ICC | 0.592 | 0.289 | 0.344 |
| ICC without the mission effect | 0.769 | **0.861** | 0.851 |

This is the most informative pair of numbers in the whole report. **The
real repeatability, once illumination is discounted, is GOOD (0.861) and
better with the clean mask than with the spectral one.** What sinks it
raw is entirely the mission effect. That is: the instrument measures the
same plant well; what cannot be done is compare between sessions without
correcting the light.

### 2.4 Cohen's d

**What question it answers.** It came from the request to explain the
metrics simply: *is this difference large or small?* — without having to
know on what scale GNDVI lives.

**How it is computed.** `reference_metrics()` (script 06). Each plant is
compared against **the controls of its same mission** (`plant_01` +
`plant_06` concatenated), not against a global control — this way the
illumination effect of that session cancels:

```
sp = sqrt( ((n_a-1)*var_a + (n_ref-1)*var_ref) / (n_a + n_ref - 2) )
d  = (mean_a - mean_ref) / sp
```

It is sub-sampled to 60,000 pixels per capture with a fixed seed
(`rng(0)`) so that it is reproducible and does not depend on the mask
size.

**How to read it.** Standard convention: <0.2 negligible · 0.2–0.5 small ·
0.5–0.8 medium · >0.8 large.

**What it gave** (ExG, mean of the 3 missions):

| plant | dose (mg/L) | variety | Cohen's d |
|---|---|---|---|
| plant_06 | 0 (**control**) | CCN51 | **−0.173** |
| plant_07 | 1.5 | CCN51 | −0.046 |
| plant_08 | 3.0 | CCN51 | +0.033 |
| plant_03 | 1.0 | Nacional | +0.073 |
| plant_04 | 1.5 | Nacional | +0.131 |
| plant_01 | 0 (**control**) | Nacional | +0.164 |
| plant_05 | 3.0 | Nacional | +0.250 |
| plant_02 | 0.5 | Nacional | **+0.443** |

**All the differences between plants are "small" or "negligible"** on the
standard scale. The one most separated from the controls is `plant_02`,
which received the second **lowest** dose (0.5 mg/L). The two controls sit
one at each end of the ranking. It is the most direct way of
communicating that there is no control-vs-treated separation.

### 2.5 Wasserstein distance

**What question it answers.** Cohen's d only compares centres.
Wasserstein compares **whole distributions**: how much would the pixel
cloud of this plant have to be "moved" to coincide with that of the
control?

**How it is computed.** SciPy's `stats.wasserstein_distance(a, ref)`, same
sub-sampling and same per-mission reference as Cohen's d. It is the
integral of the difference between the two cumulative distribution
functions. It comes out in **units of the index itself**, which makes it
easy to put in context.

**How to read it.** By comparing it against the internal spread. Here: the
distances go from 0.012 to 0.053 GNDVI units, while **the spread WITHIN a
single plant is 0.117**. As distributions, the plants are much closer to
each other than to themselves.

**What it gave.** The ranking matches that of Cohen's d (`plant_02` the
farthest with 0.053; `plant_03` the closest with 0.012). That two metrics
built differently rank alike is a consistency check, not new
information.

### 2.6 MDE — minimum detectable effect

**What question it answers.** The most useful one for designing the next
campaign: *how large would the cadmium effect have to be for this design
to see it?*

**How it is computed.** `minimum_detectable_effect()` (script 06). It
inverts the power formula of a two-sample t-test:

```
df  = 2*(n_per_group - 1)
MDE = (t_{1-a/2, df} + t_{power, df}) * SD_residual * sqrt(2/n)
```

with α = 0.05 and power = 0.80. `SD_residual` comes straight from the
variance decomposition (2.2) — which is why that metric feeds this one.

**How to read it.** "With n plants per group, it would only detect
differences larger than the MDE." If the effect sought is smaller than the
MDE, the experiment cannot see it even if it exists.

**What it gave** (ExG, residual SD = 0.0092):

| Effect to detect | plants per group needed |
|---|---|
| gap between varieties (0.0345) | 3 |
| intermediate effect (0.020) | 5 |
| observed dose effect (~0.010) | **15** |

And the other way round, with the current design: **with n = 2 (the two
controls) the MDE is 0.050** — almost 1.5 times the variety gap. The
current design cannot detect even the largest effect observed in the
data.

Note: these numbers are **better** than those of the advanced-statistics
round (27 plants/group, MDE 0.069) because the clean mask lowered the
residual SD from 0.0128 to 0.0092. Improving the mask improved the
statistical power — it is the only place in the report where that
happened.

### 2.7 Dose-response correlation and its interval

**What question it answers.** The question of the project: more cadmium,
less chlorophyll?

**How it is computed.** Pearson's r between the dose and the mean GNDVI of
the 3 visits, **within the Nacional group** (n = 5), the only one with a
full dose gradient (0 / 0.5 / 1.0 / 1.5 / 3.0 mg/L). CCN51 has only 3
points. The confidence interval goes through Fisher's transformation:

```
z = arctanh(r);  SE = 1/sqrt(n-3);  95% CI = tanh(z +- 1.96*SE)
```

With n = 5, **SE = 1/√2 = 0.707** — huge.

**What it gave:**

| method | r | 95% CI |
|---|---|---|
| spectral | −0.200 | [−0.92, +0.83] |
| **exg** | −0.114 | [−0.91, +0.85] |
| sam2 | −0.167 | [−0.91, +0.84] |

**This is the most conclusive figure of the study, and it is not the one
one would want.** The interval covers almost the whole possible range: the
data are compatible with a strong negative effect AND with a strong
positive one at the same time. The correct reading **is not** "cadmium has
no effect"; it is **"this design cannot tell one case from the other"**.
The negative sign goes in the expected direction, but with this n it is
indistinguishable from noise.

Context that reinforces it: the highest GNDVI of the 8 plants (`plant_02`,
0.531) corresponds to the **second lowest dose**, and in CCN51 the pattern
is flat. **Variety** separates more than dose: Nacional − CCN51 gap =
**+0.0345**, larger than any within-variety dose effect.

### 2.8 R² matrix between the 8 indices

**What question it answers.** The request for "cross-correlation with
R²": are the 8 indices 8 different measurements or the same measurement
repeated?

**How it is computed.** `r2_matrix()` (script 07). R² = square of
Pearson's coefficient, computed **at two different levels**:

- **pixel level**: on a sample of individual pixels from the 24 captures
  together. It requires all 8 indices to be finite in that pixel, which
  **excludes every pixel with saturated RE** — it rests on the unsaturated
  fraction.
- **capture level**: on the 24 per-capture medians.

Plus `08_metric_figures.py`, which applies hierarchical clustering
(average linkage) on the 1 − R² distance and draws the dendrogram
(`met_index_families.png`).

**What it gave.** The 8 indices are really **~4 measurements**:

| family | indices | internal R² | what it measures |
|---|---|---|---|
| red edge | NDRE, CI_RE, MSR_RE | 0.85–0.97 | absorption at 730 nm |
| green | GNDVI, CI_green | 0.60 | absorption at 550 nm |
| red | NDVI, RE_R | 0.62 | absorption at 650 nm |
| CVI | CVI | — | does not group with any |

Between families R² falls to 0.00–0.24. **Direct consequence for the
study: losing CI_RE to RE saturation cost an independent axis of
information, not a redundant one.** GNDVI is not "a more stable version of
the same thing as CI_RE" — it measures something else.

**The most practical finding of this metric: two pairs behave oppositely
depending on the level.**

| pair | R² pixel level | R² capture level | reading |
|---|---|---|---|
| GNDVI – CI_green | 0.60 | **0.97** | they disagree on which specific pixel is greener, but rank the 24 images almost identically |
| NDVI – RE_R | 0.62 | **0.02** | they agree within an image and contradict each other between images |

**Choosing an index by its pixel-level correlation is a mistake if what
will be compared are captures.** For this study the capture-level matrix
rules.

**Where it fails.** It was already documented once that the pixel-level
matrix depends on **which** unsaturated pixels the mask selects: with the
spectral one, GNDVI–NDRE gave R² = 0.00; with ExG it gives 0.08 at pixel
level and 0.39 at capture level. The almost perfect orthogonality between
families is not a universal property of the dataset.

### 2.9 Moran's I

**What question it answers.** Not requested; it came from validating the
previous one. The spread of GNDVI within a plant is enormous (2.1) — is it
real leaf structure or pixel noise?

**How it is computed.** `moran_i()` (script 07). Spatial autocorrelation
over 16 × 16 px blocks with at least 50% mask coverage, comparing each
block with its neighbours:

```
I = (N/W) * sum_ij w_ij (x_i - x̄)(x_j - x̄) / sum_i (x_i - x̄)^2
```

**How to read it.** +1 = similar values are together (structure); 0 =
random spatial distribution (noise).

**What it gave** (ExG): GNDVI **0.786**, NDVI 0.711, CI_RE **0.511**.

The high value of GNDVI confirms that its internal spread is real leaf
structure, not sensor noise. The low and highly variable value of CI_RE
(range 0.37–0.76) is consistent with RE saturation removing pixels in a
spatially irregular way. **It is an independent reliability ranking**,
built without looking at any of the other metrics, and it matches them.

### 2.10 Tukey outliers

**What question it answers.** Part of the request for "more statistics":
how many pixels are extreme values?

**How it is computed.** Tukey's classical criterion: a pixel is an outlier
if it falls outside [p25 − 1.5·IQR, p75 + 1.5·IQR]. Low and high ones are
counted separately.

**What it gave** (ExG): GNDVI **1.3%**, NDVI 3.5%, CI_RE **10.7%**.

A third independent ranking that matches the two previous ones (variance
and Moran) in putting GNDVI as the most reliable and CI_RE as the most
fragile.

### 2.11 Incidence / severity

**What question it answers.** It was proposed when biotechnology-study
metrics were mentioned. They come from plant pathology, where they are
applied to diseased leaves; here they are applied to the pixel.

**How it is computed.** `incidence_severity()` (script 07):

```
threshold   = p25 of the pixels of the CONTROLS of that same mission
incidence   = % of pixels of the plant below the threshold
severity    = how far below they are, on average (% of the threshold)
affectation = incidence x severity / 100
```

**The idea is good**: it separates "many leaves slightly affected" from
"few leaves very affected", which the median merges into a single number.

**What it gave, and it has to be read with care.** It is the only metric
of the whole study that hints at a dose-response relationship, and also
the only one whose result **changes from one mask version to another**.
On GNDVI, Nacional group (n = 5), with an exact permutation of the 120
possible dose assignments:

| mask | incidence | affectation index | perm. p (affectation) | 95% CI |
|---|---|---|---|---|
| spectral | +0.550 | +0.617 | 0.267 | [−0.58, +0.97] |
| **exg (current)** | +0.618 | **+0.763** | **0.150** | [−0.37, +0.98] |
| sam2 | +0.633 | +0.623 | 0.258 | [−0.58, +0.97] |

**This contradicts what was noted in the eighth round**, where with the
ExG mask of that moment the correlation collapsed to +0.125. The
difference is that that ExG mask recovered 62.7% of the green and the
current one recovers 85.5% — hole filling and NIR growth changed it
considerably. Recomputed with the current mask, **the correlation does
not collapse: it rises.** The corrected number is given here with the
reason noted, because the old figure is still in the eighth round of the
development log and no longer applies.

**Even so, it is still not a finding, for four reasons:**

1. **The exact permutation gives p = 0.150.** Of 120 possible
   permutations, 18 give an equal or larger correlation by pure chance in
   the order of the doses.
2. **The 95% CI [−0.37, +0.98] includes zero.**
3. **It depends on a single plant.** Removing `plant_05` (the highest dose,
   3.0 mg/L) the correlation drops from +0.763 to **+0.339**. Removing any
   other one, it holds or rises. A result that rests on one point out of
   five is not a result.
4. **Multiplicity.** About 6 metrics have already been tested against
   these same 5 points (median, incidence, severity, affectation,
   Wasserstein, Cohen's d). The probability that at least one gives
   p < 0.15 by chance is high (~60%). It is exactly the trap to avoid.

**What is informative is the instability itself.** This metric moved
+0.62 → +0.12 → +0.76 across three mask versions, while the headline
conclusions (r dose-GNDVI, variety gap, ranking) moved less than 0.01 in
the same period. **A metric that depends more on how the leaf was cropped
than on the plant being measured is not ready to support a conclusion.**

**Recommendation**: if this line is to be followed, it has to be measured
with replicates in a new design — not by re-analysing these 5 points
again. It is exactly the kind of hypothesis that an experiment with ~15
plants per group (section 2.6) could truly confirm or rule out.

### 2.12 Mask metrics

**What question it answers.** Which mask is better, without hand-annotated
ground truth?

**How it is computed.** There are no annotated masks, so a **colour
reference on the RGB, independent of the four methods**, was built and
calibrated by measuring the real hue histogram (not a theoretical value):

| category | HSV criterion | % of frame |
|---|---|---|
| `SAFE_BACKGROUND` (blue tarp) | H 100–135, S > 50 | 60–67% |
| `SAFE_LEAF` (unambiguous green) | H 25–90, S > 50, V > 30 | 6–10% |
| ambiguous (pot, reflection, deep shadow) | the rest | ~25% |

The hue peak of the tarp falls at H 102–109 in **all three missions**, so
the reference does not move with illumination. From there:

- **contamination** = % of the mask that is tarp → *hard evidence*: if it
  is there, it is wrong.
- **recall** = % of the unambiguous green captured → a *LOWER bound*,
  because leaf in shadow falls into "ambiguous" and does not count.
- **purity** = % of the mask that is unambiguous green.
- **IoU** between pairs of methods = intersection / union.
- **confusion matrix** (`confusion_matrix.csv`, 15th round): TP = mask ∩
  safe leaf, FP = mask ∩ tarp, FN = safe leaf outside the mask, TN = tarp
  outside the mask, accumulated over the 24 captures; the ambiguous pixels
  take no part. For averaging an index the errors are not symmetric (a FP
  biases the value, a FN only shrinks the sample), so **precision** is the
  pertinent column — ExG 99.995% with 635 FP over 12.8 million — not F1,
  where SAM2 wins (93.4 vs 92.2).

**Declared limitation, and it is important.** The ExG mask comes from the
RGB and the HSV reference also comes from the **same** RGB. They are not
the same rule (IoU 0.838 between both; if they were it would give ~1.0),
but **they share the bias of looking only at visible colour: the reference
cannot detect leaf that the RGB does not see as green.** Every reported
recall is measured against an incomplete ceiling. That was precisely the
reason for adding `grow_by_nir()`.

**Own error, corrected midway through the analysis.** The recall was first
measured against "NIR > Otsu" and came out 47.9%. Before reporting it the
reference was checked: in Mission 1 that threshold classifies as leaf
**37–56% of the frame** when the real green is 8–18%. It was bringing in
tarp — with diffuse light the tarp is also bright in NIR and the histogram
is not bimodal. The valid reference is the HSV one; with it the recall is
63%, not 48%. It is noted in the docstring of `audit_the_24()` so that
nobody repeats the shortcut.

---

## 3. Results with the three methods matched

Master table. Everything recomputed on 2026-09-09 with the same
post-processing methodology for the three methods:

| | spectral | **exg** | sam2 |
|---|---|---|---|
| **Mask** | | | |
| incorporated tarp | 9.61% | **0.005%** | 2.09% |
| recall of the green | 71.5% | 85.5% | **89.4%** |
| leaf pixels (24 captures) | 12,676,898 | 13,400,888 | 14,932,018 |
| **GNDVI variance** | | | |
| between missions | 15.3% | 45.0% | 40.3% |
| between plants | 70.1%\* | 49.3% | 53.0% |
| residual | 14.6% | **5.7%** | 6.7% |
| residual SD | 0.0128 | **0.0092** | 0.0094 |
| **Repeatability** | | | |
| raw ICC | 0.592\* | 0.289 | 0.344 |
| ICC without mission | 0.769 | **0.861** | 0.851 |
| **Power** | | | |
| MDE with n = 2 | 0.069 | **0.050** | 0.051 |
| **Conclusions of the study** | | | |
| r dose-GNDVI (Nacional) | −0.200 | −0.114 | −0.167 |
| 95% CI of that r | [−0.92, +0.83] | [−0.91, +0.85] | [−0.91, +0.84] |
| Nacional − CCN51 gap | +0.0374 | +0.0345 | +0.0333 |
| lowest plant | plant_06 (control) | plant_06 (control) | plant_06 (control) |
| highest plant | plant_02 | plant_02 | plant_02 |
| Cohen's d plant_02 | +0.458 | +0.443 | +0.411 |

\* inflated by background contamination growing with the mission — see
2.2.

**Three readings:**

1. **The conclusions of the study do not depend on the mask method.** The
   three agree that there is no control-vs-treated separation, that the r
   dose-GNDVI is not distinguishable from noise, on the variety gap
   (+0.033 to +0.037) and on the ranking of plants. It is a real
   robustness check: three segmenters built with different logics
   (spectral, colour, neural network) reach the same verdict.

2. **What DOES change with the mask is how much variance has to be
   attributed to illumination**, and ExG makes that number more honest
   (45% mission) rather than more favourable (15.3%, inflated by
   contamination).

3. **ExG and SAM2 are now almost equivalent.** IoU 0.902 in production,
   almost the same statistical numbers. The remaining difference: SAM2
   recovers 3.9 more points of green but brings in 2.08 more points of
   background, because it fills the gaps between leaves with pot, soil and
   shadow. **Lower variance is not better measurement if part of what is
   averaged is not the object of study.** ExG is kept as the method of this
   experiment and SAM2 documented for future work that needs the full
   plant object (canopy area, growth).

---

## 4. What survives the change of mask and what does not

This is what justifies all the segmentation work of the recent rounds,
and it is the most practical criterion available for knowing which number
to trust.

**Survives any mask** (varies less than 0.01 between the three methods):

- r dose-GNDVI in Nacional: −0.200 / −0.114 / −0.167, always with a CI
  that covers almost the whole range
- variety gap: +0.0374 / +0.0345 / +0.0333
- lowest plant `plant_06` (control) and highest `plant_02`, in all three
- Cohen's d of `plant_02`: +0.458 / +0.443 / +0.411, always a "small to
  medium effect"

**Does not survive** — three derived metrics that change with the mask:

| result | with spectral mask | with current ExG mask | verdict |
|---|---|---|---|
| skewness changes sign between M1 and M2/M3 | +0.202 / −0.272 / −0.192 | −0.229 / −0.250 / −0.207 | **disappears** |
| total orthogonality between index families | GNDVI–NDRE R² = 0.00 | 0.08 (pixel), 0.39 (capture) | attenuates |
| incidence/affectation vs dose | +0.617 | +0.763 (went through +0.125) | **unstable** |

**The skewness one is new in this round.** It was documented as a "side
finding that supports the illumination thesis": the shape of the pixel
distribution changed sign between Mission 1 and Missions 2–3 in all 8
plants at once, which a real physiological change would not synchronize
like that. With the clean mask **the skewness is negative in all three
missions**, with ExG and with SAM2. The sign change was tarp
contamination, not the shape of the leaf distribution.

This **does not change the verdict on illumination** — the GNDVI jump from
M1 to M2 is still there and is in fact LARGER with the clean mask (+0.044
with ExG against +0.025 with the spectral one, mean of the 8 plants). What
falls is one of the supporting arguments. Worth noting so as not to repeat
it.

**The incidence one is the most instructive case, and it forces a
correction of what was noted.** Its path across three mask versions was
+0.617 (spectral) → +0.125 (ExG of the 8th round, recall 62.7%) →
**+0.763** (current ExG, recall 85.5%). In the eighth round it was
concluded that the signal "collapsed with the clean mask" and that it was
background-contamination geometry. **With the current mask that no longer
holds**: the correlation not only does not collapse, it is the highest of
the three. See 2.11 for the detail and the four reasons why it is still
not a finding (permutation p = 0.150, CI that includes zero, dependence on
a single plant, multiplicity).

**The general lesson, reformulated.** It is not "the clean mask kills the
false signals" — that turned out to be too optimistic. It is more
uncomfortable and more useful: **the headline conclusions are robust to
the mask and the derived metrics are not, in any direction.** A metric
that moves ±0.6 depending on how the leaf was cropped is not measuring the
plant. Before believing any new second-order result, the first control is
to recompute it with the other two masks and see how much it moves.

---

## 5. How this connects with the literature

Previous studies were searched to see whether what came out here is
consistent with what is published. Three blocks: the choice of index, the
effect of cadmium in cacao, and the illumination confounding.

### 5.1 The choice of GNDVI is well founded

GNDVI was proposed by
[Gitelson, Kaufman and Merzlyak (1996), *Remote Sensing of Environment* 58(3):289–298](https://digitalcommons.unl.edu/cgi/viewcontent.cgi?article=1151&context=natrespapers)
precisely because **it has a larger dynamic range and more sensitivity to
chlorophyll variations than NDVI**. The physical argument is the one seen
in these data: in the red, the leaf absorbs almost everything even with
little chlorophyll, so the red band saturates; in the green the absorption
is weaker and the index keeps responding. A recent multispectral UAV
study reports GNDVI as the index **most correlated with chlorophyll
content (r = 0.82)** among those evaluated
([Frontiers in Plant Science, 2025](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1643945/full)).

**It matches what was measured here**, although by a different route:
GNDVI was not validated against laboratory chlorophyll (there is none),
but against stability criteria — variance, Moran's I and Tukey outliers,
three independent rankings that put GNDVI first and CI_RE last.

The **NDVI ceiling** that was observed (0.71–0.78, with little
differentiation between plants) is also a well-documented phenomenon: in
dense canopies the red reflectance saturates by chlorophyll absorption
while the NIR keeps growing by multiple scattering, so NDVI stops
responding
([review of NDVI saturation, ISPRS J. 2025](https://www.sciencedirect.com/science/article/abs/pii/S0924271625002394)).
It is not a calculation failure.

### 5.2 The CI_RE case is specific to this sensor

Red-edge indices of the CI_RE type come from
[Gitelson and Merzlyak (1996), "Detection of Red Edge Position and Chlorophyll Content by Reflectance Measurements Near 700 nm"](https://www.sciencedirect.com/science/article/abs/pii/S0176161796802859),
where the ratio R750/R700 correlates with chlorophyll at r² > 0.95. In
later work the red-edge CI is among the most accurate indices for
estimating chlorophyll.

**Here it did not work, and the reason does not contradict that
literature: the RE band of the M3M is at 730 nm, not 700–717 nm.** At
730 nm one is already on the NIR shoulder, where the cacao leaf is very
reflective at short distance — and the camera auto-exposes each band
separately, giving RE the highest gain of the four (11.75 and 23.5,
against 3.55 and 11.4 for NIR). Result: **RE saturates in 61–98% of the
leaf pixels inside the mask, 23 of 24 captures end up
`CI_RE_reliable = False`**. It is not that the index is wrong; it is that
this sensor, at this distance, cannot measure it.

That the literature reports the red edge as the best route to chlorophyll
and that here it is the worst is **exactly why section 2.8 matters**:
losing CI_RE cost an independent axis of information, not a redundant
one.

### 5.3 Cadmium in cacao: published work uses other dose units and far more replicates

This is the most relevant part for interpreting the null result. The
studies that do detect a Cd effect on chlorophyll in cacao express the dose
per kg of soil and use sample sizes **very different** from those of this
experiment:

| study | Cd dose | n | effect on chlorophyll |
|---|---|---|---|
| [Fernández-Paz et al. (2021), *Frontiers in Plant Science*](https://pmc.ncbi.nlm.nih.gov/articles/PMC8733334/) | 0.43 vs **7.49 mg/kg** in soil | 4 replicates × 10 plants | yes, genotype-dependent; photosynthesis −40% in PA121 |
| [Unraveling cadmium stress in cacao, *S. Afr. J. Bot.* (2025)](https://www.sciencedirect.com/science/article/abs/pii/S0254629925004600) | controlled conditions, 2 hybrid populations | — | yes; G2 keeps more chlorophyll than G1 |
| [Photosynthetic, antioxidative... responses of young cacao plants to Cd (2017)](https://pubmed.ncbi.nlm.nih.gov/28614756/) | gradient in soil | — | reduction of pigments and damage to the photosynthetic machinery |
| **this experiment** | **0 – 3 mg/L** | **1 plant per dose** | not detectable |

**Two differences that may explain the null result without having to invoke
"cadmium does nothing":**

1. **Dose not directly comparable.** The studies that see an effect
   apply mg/kg of soil. Here 0-3 mg/L were applied in the soil-root zone
   (the unit was confirmed as mg/L on 2026-10-22; earlier versions of this
   report said µg/L and argued that the dose was orders of magnitude lower
   — that argument is withdrawn). Converting mg/L of applied solution to
   mg/kg of soil needs the application volume, frequency and soil mass,
   which are not recorded, so it cannot be said whether the doses are of the
   same order. Several works also report a
   **non-monotonic effect at low doses** — in lettuce, concentrations of 1
   and 5 mg/kg *increase* relative chlorophyll and only 10 and 20 mg/kg
   reduce it ([Agronomy 14(3):427, 2024](https://www.mdpi.com/2073-4395/14/3/427)).
   That `plant_02`, with the second lowest dose, has the highest GNDVI of
   the 8 is compatible with that pattern, although with n = 1 per dose it
   is not interpretable.

2. **Replicates.** Fernández-Paz et al. use 4 replicates × 10 plants per
   treatment. Here there is **1 plant per dose**. Our own power
   calculation (2.6) says ~15 plants per group would be needed for the
   observed effect. The literature does not contradict the design of this
   experiment: it sizes it.

**And the most interesting match**: the same Fernández-Paz work finds that
**the genotype modulates the response to Cd**, with narrow-sense
heritability for chlorophyll content of h² = 0.19, and the 2025 study
finds that one hybrid population (G2) keeps more chlorophyll than the
other under the same Cd. Here exactly the same order of importance was
observed: **variety (Nacional vs CCN51, gap +0.0345) separates more than
dose within each variety**. It is the finding of this dataset that best
matches the published work — and it was not the one sought.

### 5.4 The illumination confounding is a known problem, not a defect of this work

The dominant limit of this dataset is that Mission 1 was captured under
diffuse light (overcast sky) and Missions 2–3 under more direct light,
without a calibration panel that would allow discounting it. This is well
documented in the multispectral UAV literature: illumination changes due
to cloudiness affect radiometric accuracy, and **neither auto-exposure nor
conventional calibration compensates for them adequately**
([Swaminathan et al., *The Plant Phenome Journal*, 2024](https://acsess.onlinelibrary.wiley.com/doi/10.1002/ppj2.70005)).
The standard recommendation is a calibration panel on the ground plus a
synchronized downwelling irradiance sensor.

A nuance that **supports** continuing to use normalized indices: several
works report that normalized band ratios (NDVI, NDRE, CI) reduce the
inaccuracy considerably, and that the slopes of index-vs-field-measurement
models stay approximately constant between different weather conditions
([Comput. Electron. Agric., 2024](https://www.sciencedirect.com/science/article/abs/pii/S0168169924002126)).
That is: comparing plants **within** the same session is defensible; it is
the comparison **between** sessions that needs the panel. It matches
exactly what the ICC says (2.3): repeatability 0.861 once the mission
effect is discounted, 0.289 without discounting it.

### 5.5 The choice of ExG as segmenter

ExG comes from [Woebbecke et al. (1995)](https://www.sciencedirect.com/science/article/abs/pii/S0168169908001063)
and is still a standard for separating vegetation from background in RGB.
The literature reports the same limitation measured here: **ExG separates
vegetation from soil well but performs worse when the illumination is very
high or very low**. In this dataset that showed up as the 15–23% of
unambiguous leaf that ExG did not capture, which turned out to be
**bright** leaf, not leaf in shadow (mean V of 145 in the lost pixel
against 119 in the captured one): specular reflection, which being
spectrally neutral raises R and B and sinks (2G−R−B).

It also matches the published work that **combining ExG with Otsu is the
standard** and that its weak point is complex backgrounds. Here the
background is uniform blue tarp, the most favourable case possible for
ExG — hence the 0.005% contamination, a value hard to match in the open
field with bare soil.

**What was not found in the literature** is someone who solves the part
that took the most work here: transferring the mask from the RGB sensor to
the multispectral cube when **they are different physical sensors with
different fields of view**, at proximal distance where the parallax is
20–25 px. Most work with the Mavic 3M or MicaSense either works at flight
altitude (where parallax is negligible) or segments directly on the MS
bands. Here both alternatives were tried and neither works: segmenting
the NIR-RE-R false colour with SAM2 **segments the tarp in half the cases**
(54.5% and 78.9% tarp in two of the four captures tried), and GrabCut
fails for the same reason — the contrast of the false colour is too weak.
The RGB + homography route is not a preference, it is a necessity of this
setup.

---

## 6. What can and cannot be claimed

**Can be claimed, with the three mask methods in agreement:**

- The pipeline runs correctly and reproducibly on the 24 captures.
- The 8 plants are in a narrow GNDVI range that is physiologically
  plausible for healthy nursery seedlings (0.460–0.531), with nothing near
  severe chlorosis (~0.2–0.3).
- There are **real and stable** differences between plants: the ranking
  holds between visits and the ICC discounting mission is 0.861.
- Those differences **do not line up with the control-vs-treated design nor
  with the dose**. They line up better with **variety**, which matches the
  genotype literature in cacao (5.3).
- The instrument measures well **within** a session. Between sessions it
  does not, and that is a limit of the setup, not of the software.

**Cannot be claimed:**

- That cadmium does not affect chlorophyll. The CI of the correlation
  ([−0.91, +0.85]) is compatible with a strong effect in either direction.
  The correct statement is "this design cannot distinguish it".
- Anything in physical units. Everything is a **relative** index on
  pseudo-reflectance without a panel, not comparable in absolute value
  with other studies.
- Anything about CI_RE in this dataset. 23 of 24 captures are not reliable
  because of RE saturation.

**It remains an open hypothesis, not a result:** the affectation index
(incidence × severity) correlates with the dose at r = +0.763 in Nacional
with the current mask. Exact permutation p = 0.150, CI [−0.37, +0.98],
and it drops to +0.339 when a single plant is removed. It is the only
metric that points to a dose-response relationship and **it cannot be
confirmed or ruled out with these 5 points**. It deserves to be measured
with replicates, not re-analysed here (see 2.11).

**Recommended priority to continue** (unchanged from the previous round,
now with more evidence):

1. **Radiometric calibration panel in the field.** It is the dominant
   limit. The ICC quantifies it: 0.289 → 0.861 is what is recovered by
   discounting illumination.
2. **Increase replicates per dose.** The concrete number is ~15 plants per
   group for the observed dose effect, 3 for the variety gap (with the
   current residual SD of 0.0092).
3. **Deciding the definitive mask is of LOWER priority than it seemed.** It
   changes no conclusion of the study, it only makes a problem that already
   existed more visible. ExG remains the recommended one.

---

## 7. Where each file is

```
pipeline/outputs/
  exg/tables/       master_indices.csv            24 rows, median+IQR of 8 indices
                    distribution_statistics.csv   72 rows, ~18 statistics (2.1)
                    full_metrics.csv              192 rows, + Moran and outliers (2.9, 2.10)
                    reference_metrics.csv         24 rows, Wasserstein and Cohen's d (2.4, 2.5)
                    pixel_correlation.csv         R^2 matrix, pixel level (2.8)
                    capture_correlation.csv       R^2 matrix, capture level (2.8)
                    incidence_severity.csv        72 rows (2.11)
                    mission_descriptives.csv      per plant and mission (script 17)
                    mission_variation.csv         change between missions (script 17)
  exg/figures/      est_*.png    variance, plant effect, power, dose-response
                    met_*.png    correlation, index families, Moran, incidence
                    series_/heatmap_/boxplot_ GNDVI, NDVI, CI_RE
  exg/maps/         72 QA PNG maps (8 plants x 3 missions x 3 indices)
  exg/pixels/       72 _px.npy -- the input of ALL the metrics

  sam2/             IDENTICAL structure, same file names
  spectral/         IDENTICAL structure

  segmentation/     what COMPARES the methods with each other
    tables/         mask_evaluation.csv       the masks x 24 captures x 2 stages
                    cross_iou.csv             IoU between pairs of methods
                    confusion_matrix.csv      production masks vs HSV reference
    tables/exg/     registration_quality.csv  inliers, scale, recall per capture
                    contrast_by_band.csv      inside/outside contrast in G, R, RE, NIR
    tables/sam2/    the same two, computed with SAM2
    figures/        fig_comparison_plant_XX.png  the 3 methods side by side
                    fig_exg_vs_sam2.png
                    fig_mask_metrics_{raw,production}.png
    figures/exg/    fig_mask_transfer.png        the RGB -> MS path
                    fig_raw_vs_production.png
                    fig_bands_plant_XX.png       the mask on the 4 bands
    figures/sam2/   the same, computed with SAM2
```

**Why figures and tables are separated by method in `segmentation/`**: all
of them depend on which mask is used, and without separating them it was
easy to look at a SAM2 figure believing it was ExG. Worse: running script
15 with `sam2` silently overwrote the `exg` CSVs, because they shared a
name. That is fixed.

**To reproduce everything from scratch**, see [USAGE_GUIDE.md](USAGE_GUIDE.md).
In short:

```
cd pipeline
python run_all.py                       # every step, in order (~1 h)
# or only the index chain of one method:
python run_pipeline.py exg              # cubes + masks + indices + maps
python 07_full_metrics.py exg           # 8 indices, R^2, Moran, incidence
python 06_advanced_statistics.py exg
python 08_metric_figures.py exg
```

Changing `exg` to `sam2` or `spectral` produces the equivalent set in its
own folder, without overwriting anything.
