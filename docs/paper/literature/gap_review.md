# Is the research gap defensible?

**PixelCacao · Pre-submission assessment for Plant Methods · 13 December 2026**

> **Yes, if the claim is narrowed.** Earlier studies already show that acquisition settings can alter measured plant damage and that segmentation methods differ in their response to light. The clearest contribution here is to express the response of seven fixed classifiers to scene-derived colour shifts as a change in estimated damaged leaf area, in percentage points.

### What the evidence supports

The most direct precedent is [Ojeda-Martinez et al. (2020), Fig. 2](https://link.springer.com/article/10.1186/s12870-020-02584-0). They assessed mite damage on Arabidopsis rosettes with three automatic methods, six brightness and contrast settings and two backgrounds. Their estimates varied with acquisition conditions. A reviewer could reasonably cite this paper against any broad claim of being first to quantify lighting-related damage errors.

In *Plant Methods*, [Sadeghi-Tehran et al. (2017), Figs. 7–8](https://link.springer.com/article/10.1186/s13007-017-0253-8) compared six methods for estimating green cover as field illumination changed. In cucumber, [Omarov et al. (2026), Fig. 15](https://doi.org/10.3389/frai.2026.1918322) compared segmentation models under synthetic image changes. Comparing algorithms under changing light is therefore an established approach.

### What appears distinctive

I found no exact match among the studies examined for the following combination. Each element matters to the interpretation.

1. **Source of the changes.** The concrete floor in the original campaign provides paired estimates of RGB channel ratios between sessions.
2. **Controlled comparison.** Within each photograph the same mask, sampled pixel locations and fitted classifiers are retained. Gains change the colours given to each classifier.
3. **Outcome.** The study reports how much the combined yellow and brown fraction moves in percentage points, then compares the distribution of those shifts with observed tray changes.

This answers a practical question for archived RGB photographs. A classifier can be insensitive to colour shifts yet systematically misclassify tissue. Independent ratings address that separate concern.

### Confidence and access

**Strong evidence of prior work on the broad question. Provisional evidence for the narrower gap.** Scopus and Web of Science Core Collection did not return authorised search results. This assessment draws on open databases, citation tracking and selected primary papers. The manuscript’s database check remains open.

---

# Closest studies and their limits

The most relevant comparison is the response variable. A percentage of misclassified pixels, a change in a colour coordinate and a percentage-point change in estimated severity answer different questions.

| Prior study | What the study evaluated | Distinction for PixelCacao |
|---|---|---|
| [Ojeda-Martinez et al. 2020](https://doi.org/10.1186/s12870-020-02584-0) · Arabidopsis | Estimated damage in square millimetres against a manual reference across scanner settings and backgrounds. Some thresholds were condition-specific. | Closest precedent for damage measurement. PixelCacao keeps the classifier fixed and derives colour scenarios from session pairs. |
| [Sadeghi-Tehran et al. 2017](https://doi.org/10.1186/s13007-017-0253-8) · wheat | Compared green-cover algorithms during the day and throughout crop development. | Green cover is measured relative to the scene. PixelCacao measures damaged fraction within a fixed visible leaf mask. |
| [Yu et al. 2017](https://doi.org/10.1186/s13007-017-0168-4) · wheat | Found systematic illumination-related variability in canopy cover with threshold and machine learning methods. | Supports the rationale for paired comparisons. Repeated photographs also change the recorded scene. |
| [Omarov et al. 2026](https://doi.org/10.3389/frai.2026.1918322) · cucumber | Studied continuous lesion severity. Figure 15 compares Dice scores after changes in brightness, contrast and other conditions. | Demonstrates that image perturbation tests already exist. Dice describes spatial overlap. A net area shift can be zero even when many labels change. |
| [Mallipudi and Dara 2026](https://doi.org/10.1007/s10791-026-10562-7) · plant stress | Paired clean and perturbed predictions, including a 20% brightness increase or decrease. Section 4.9 reports robustness of grading. | Generic brightness stress tests differ from applying the measured distribution of RGB ratios and reporting signed changes in area fraction. |
| [Romero-Benavides et al. 2026](https://doi.org/10.1111/ppa.70191) · coffee | Compared methods under field variability and discussed false lesion detections from shadows and other symptoms. | Field accuracy combines lighting, symptoms, background and scene difficulty. Here, the input pixels are paired across colour scenarios. |
| [Bills et al. 2026](https://doi.org/10.1094/PHP-06-25-0165-SC) · soybean | Reported that lighting inconsistencies during 3D scanning affected lesion-area estimates. Abstract reviewed. | Further evidence against broad novelty. The acquisition modality and analysis differ. |

**A useful distinction for the Discussion.** If 5% of leaf pixels switch from green to damaged and another 5% switch the other way, the net change is zero despite 10% disagreement. This hypothetical example explains why stability and accuracy require different tests.

---

# Positioning the manuscript

### Three edits before submission

**Abstract.** Replace “This part is rarely reported.” A frequency claim would need a defined denominator and a systematic count of prior reports. State the measurement objective directly.

**Introduction.** Replace the gap paragraph after the discussion of colour calibration. The cited papers in the current draft do not exhaust the prior literature. Suggested text follows.

> Archived image series may lack a colour chart. In wheat, illumination affects estimates of canopy cover, and segmentation methods differ in their sensitivity to these changes (Yu et al., 2017, Sadeghi-Tehran et al., 2017). In Arabidopsis, changing scanner brightness, contrast and background altered estimates of mite damage across analysis methods (Ojeda-Martinez et al., 2020). Recent work has also compared lesion segmentation under simulated changes in illumination (Omarov et al., 2026). For repeated photographs of a canopy, how much would the estimated fraction of visibly damaged tissue change if the same leaf pixels were rendered with the range of colour shifts observed on a reference surface across sessions?

**Discussion.** Present the 95th percentile as a descriptive summary of the tested simulations while the threshold interpretation remains under review. A literature gap cannot establish that an observed change exceeding a percentile represents biological damage. Exposure, shadows, movement and the changing visible area remain relevant.

### Where other work fits

- [Chopin et al. (2018)](https://doi.org/10.1186/s13007-018-0308-5) addressed field colour consistency. [Wakholi et al. (2026)](https://doi.org/10.1002/ppj2.70067) measured correction performance using colour differences and mean squared error. [Elliott et al. (2022)](https://doi.org/10.1186/s13007-022-00906-x) observed residual variation in cassava images even with a ColorChecker.
- [Cai et al. (2016)](https://doi.org/10.1371/journal.pone.0157102) addressed blur-related colour distortion in senescence. [Serouart et al. (2022), section 4.2](https://doi.org/10.34133/2022/9803570) examined brightness and segmentation errors. [Zenkl et al. (2026)](https://doi.org/10.1186/s13007-026-01593-8) studied spatial uncertainty in severity.
- [Flores-Riera et al. (2026)](https://doi.org/10.1007/s40858-026-00845-1) assessed field severity across variable conditions. A [tobacco preprint](https://doi.org/10.20944/preprints202611.1132.v1) also examined brightness robustness. Its abstract was used for context only.
- [Martínez-Solís et al. (2026)](https://doi.org/10.3390/agriengineering8070277) evaluated cacao pod segmentation. The species alone is a weak basis for novelty. The present contribution concerns measurement in visible canopy tissue.

The three annotators can assess label accuracy. The bench test can examine whether a reference predicts colour changes under the tested conditions. Neither establishes tissue Cd content or diagnoses the cause of discoloration.

---

# Search scope and audit trail

**Coverage through 11 December 2026 · Review completed 13 December 2026**

| Search stage | Result | Interpretation |
|---|---|---|
| Scopus | Access unavailable | No authorised result set. The API returned an authentication error. |
| Web of Science Core Collection | Access unavailable | No authorised result set. Opening a landing page did not supply search records. |
| OpenAlex | 352 hits | Includes repeated hits across searches. |
| Europe PMC | 69 hits | Includes repeated hits across searches. |
| Combined open searches | 305 distinct records | 248 OpenAlex only, 6 Europe PMC only, 51 shared. These include preprints, datasets and off-topic results. |
| Forward citations | 117 links | 112 distinct OpenAlex IDs citing three studies. Kept separate from the keyword search. |

### How the evidence was selected

Nine keyword families covered symptoms and lighting, detectable change, cacao, calibration, fractional cover, brightness, senescence, tissue damage and perturbations. Searches used title and abstract fields. Two families were split by year for retrieval. Records were combined by DOI, with normalized title matching for records lacking a DOI. Preprints and articles with different DOIs can remain distinct.

Of the 305 records, 275 had abstract text. A keyword rule flagged 134 for attention. It missed relevant papers, including the wheat comparison and the coffee study, so the flag was not an exclusion criterion. I examined selected records, citation leads, primary sources and additional web results. This is a targeted review. It does not represent independent full-text screening of all records.

### Scopus and Web of Science checks still needed

The [Open Ukrainian Citation Index entry for the Arabidopsis paper](https://ouci.dntb.gov.ua/en/works/45ERbQ24/), [the wheat comparison](https://ouci.dntb.gov.ua/en/works/lx1pR029/) and [the coffee paper](https://ouci.dntb.gov.ua/en/works/9jdWVeRj/) each report coverage in both databases. These are indirect indexing checks. They establish useful known records for testing retrieval.

The accompanying query files use [Scopus Advanced Search](https://www.elsevier.support/scopus/answer/how-can-i-best-use-the-advanced-search) and [Web of Science field tags](https://webofscience.zendesk.com/hc/en-us/articles/26916347018257-Web-of-Science-Core-Collection-Advanced-Search-Field-Tags). Record dates, collections and counts separately. Review any paper combining scene-derived shifts, fixed pixels and changes in estimated severity. If such a paper is found, describe the work as an extension and compare the two procedures directly.

**Editorial decision.** Keep the database confirmation open. A positive statement of what the study measures is defensible now without a first-ever claim.
