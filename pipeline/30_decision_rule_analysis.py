"""
30_decision_rule_analysis.py
============================
Why do the nearest-centroid classifiers of script 24 move more under colour
drift than the other four? This script answers it by changing ONE part of
the decision rule at a time, on the same pixels, drifts and training labels as
script 25, and adds three decision-rule families that script 24 does not
have. Scripts 24, 25 and 26 and their tables are NOT changed: the seven
published classifiers and every number reported for them stay as they are.

WHY
---
Script 24 confounds three things. The centroid classifiers (1) measure plain
Euclidean distance, (2) use no class prior, and (3) two of them include the
lightness L*; the Gaussian mixture, SVM and HGB model the shape of each
class, apply the attenuated prior (prior^0.7), and the mixture works in
CIELAB like the CIELAB centroid. The Discussion could only say that the
results are "consistent with" a mechanism. Here every step is a paired
contrast with a tray-bootstrap interval.

THE FACTORIAL (16 rules, all fitted on the shared capped draw of script 24)
---------------------------------------------------------------------------
  space        lab   L*, a*, b* (CIE units, from 8-bit OpenCV Lab, as script 24)
               ab    a*, b* only (lightness dropped)
  class model  centroid  isotropic Gaussian with one pooled variance
                         (= nearest centroid, Euclidean distance)
               lda       one pooled full covariance (Mahalanobis distance)
               qda       one full covariance per class
               gmm       3-component full-covariance mixture per class
                         (script 24's GMM_PARAMS)
  prior        flat      equal priors
               prior     log prior = 0.7 x log(class share of the refined
                         labels), the attenuation of HGB v2 and of script 24
Names: <space>_<model>_<prior>. Two cells ARE published classifiers:
lab_centroid_flat = cielab_centroid and lab_gmm_prior = gaussian_mixture.
The script recomputes them and stops if they differ from script 25.

OTHER DECISION RULES
--------------------
  m1_centroid_flat   script 24's M1-referenced centroid, recomputed (anchor).
  m1_qda_flat        each tray's own M1 class means AND covariances (CIELAB),
                     equal priors; a class with < M1_MIN_PX pixels in M1 takes
                     the pooled class Gaussian (same fallback rule as script 24).
  m1_qda_prior       the same with the pooled attenuated prior.
  nb_hsv_flat /      naive Bayes on the OpenCV H, S, V channels: one smoothed
  nb_hsv_prior       histogram per class and channel (hue circular), the
                     per-pixel classifier of tools such as PlantCV.
  one_class_a01 /    novelty detection: a 3-component mixture of HEALTHY
  one_class_a05      training pixels only (CIELAB); a pixel is damaged when
                     its log-likelihood falls below the alpha quantile of the
                     healthy training pixels (false-alarm rate alpha = 1 % or
                     5 %). No chlorotic or necrotic example is needed. Damaged
                     pixels are split between chlorotic and necrotic by the
                     nearer of the two training centroids (class maps only;
                     severity does not depend on it).

CHECKS OF THE PUBLISHED CLASSIFIERS
-----------------------------------
  hue_rule_circular  hsv_hue_rule with OpenCV H >= 150 (300-358 deg, red side
                     of the hue circle) called necrotic instead of healthy.
  lab_gmm5_prior     gaussian_mixture with 5 components instead of 3.
  rbf_svm_n1000      rbf_svm with 1000 Nystroem components instead of 300;
                     scored on the identity and the 96 measured pairs only
                     (cost), so it has Q95 but no beta.

THE NUMBERS (definitions of script 25)
--------------------------------------
  beta     slope through the origin of |kappa| on the neutral Delta E over the
           controlled chromatic drifts; beta_exposure the same on exposure.
  q95      95th percentile of |kappa| over the 32 photos x 96 measured floor
           pairs (script 25's "mdc95"); also its chromatic-only and
           exposure-only parts.
  CIs      cluster bootstrap over the 8 trays, BOOT resamples, the SAME tray
           resample for every rule (paired), percentile intervals.
  contrasts  B - A for each one-factor step, with its paired CI and the number
           of trays where B > A when each tray is taken alone; "mean" rows
           average the step over the other factors.

READ BEFORE QUOTING
-------------------
EXPLORATORY: specified after the results of scripts 25-26. Many contrasts,
no multiplicity adjustment; 8 clusters are few for a percentile bootstrap;
gains, fitted rules and pixel draws are held fixed. A rule that moves less is
not therefore more accurate: the prior lowers every severity, and accuracy
needs the independent point ratings (script 29 scores these rules too).

OUTPUT  outputs/rgb_drift/
  tables/decision_rule_definitions.csv   rule: family, factors, parameters
  tables/decision_rule_drift.csv         rule: beta, q95 (+ parts), CIs, severities
  tables/decision_rule_contrasts.csv     one-factor steps: differences, CIs, trays
  tables/decision_rule_severity.csv      rule x photo: unperturbed severity (sampled px)
  figures/fig_decision_rule_ladder.png

Usage (from pipeline/):  python 30_decision_rule_analysis.py      (~45 min, serial)
Needs the tables of script 25.
"""

import importlib.util
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).parent


def _import(path, name):
    """Loads a numbered script as a module (read only: its main() is not run)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S25 = _import(BASE / "25_drift_sensitivity_mdc.py", "s25")
S24, paths = S25.S24, S25.paths
GREEN, BROWN, YELLOW = S24.GREEN, S24.BROWN, S24.YELLOW
CLASSES = S24.CLASSES
CLS = np.array(CLASSES, np.uint8)

BOOT_SEED = 20261217
BOOT = 2000
CHUNK = 1_000_000
SPACES = ("lab", "ab")
MODELS = ("centroid", "lda", "qda", "gmm")
PRIORS = ("flat", "prior")
ONE_CLASS_ALPHA = {"one_class_a01": 0.01, "one_class_a05": 0.05}
NB_SIGMA = 2.0            # histogram smoothing, bins
HUE_WRAP = 150            # OpenCV hue (0-179) from which the circle is back on the red side
SVM_CHECK_COMPONENTS = 1000

FACTORIAL = tuple(f"{s}_{m}_{p}" for s in SPACES for m in MODELS for p in PRIORS)
OTHERS = ("m1_centroid_flat", "m1_qda_flat", "m1_qda_prior", "nb_hsv_flat", "nb_hsv_prior",
          "one_class_a01", "one_class_a05")
CHECKS = ("hue_rule_circular", "lab_gmm5_prior", "rbf_svm_n1000")
RULES = FACTORIAL + OTHERS + CHECKS
ANCHORS = {"lab_centroid_flat": "cielab_centroid", "lab_gmm_prior": "gaussian_mixture",
           "m1_centroid_flat": "m1_centroid"}
SPACE_LABEL = {"lab": "CIELAB", "ab": "a*b*"}
MODEL_LABEL = {"centroid": "nearest centroid", "lda": "shared covariance (LDA)",
               "qda": "class covariance (QDA)", "gmm": "3-component mixture"}
PRIOR_LABEL = {"flat": "equal priors", "prior": "prior^0.7"}


def label(rule):
    if rule in FACTORIAL:
        s, m, p = rule.split("_")
        return f"{SPACE_LABEL[s]} {MODEL_LABEL[m]}, {PRIOR_LABEL[p]}"
    return {"m1_centroid_flat": "M1 centroid (published rule)", "m1_qda_flat": "M1 QDA, equal priors",
            "m1_qda_prior": "M1 QDA, prior^0.7", "nb_hsv_flat": "naive Bayes HSV, equal priors",
            "nb_hsv_prior": "naive Bayes HSV, prior^0.7", "one_class_a01": "one-class healthy, alpha 1 %",
            "one_class_a05": "one-class healthy, alpha 5 %", "hue_rule_circular": "hue rule, circular hue",
            "lab_gmm5_prior": "Gaussian mixture, 5 components",
            "rbf_svm_n1000": "RBF SVM, 1000 components"}.get(rule, rule)


# ==========================================================================
# GAUSSIAN SCORES
# ==========================================================================
class Gauss:
    """One Gaussian per class: means (3, d), precision (3, d, d), log det (3,)."""

    def __init__(self, mus, covs):
        self.mu = np.asarray(mus, np.float64)
        self.prec = np.stack([np.linalg.inv(c) for c in covs])
        self.logdet = np.array([np.linalg.slogdet(c)[1] for c in covs])

    def score(self, F, i, with_logdet=True):
        d = np.asarray(F, np.float64) - self.mu[i]
        q = np.einsum("ij,jk,ik->i", d, self.prec[i], d)
        return -0.5 * q - (0.5 * self.logdet[i] if with_logdet else 0.0)


def F64_means(F, y):
    return np.stack([F[y == c].mean(0) for c in CLASSES])


def pooled_covariance(F, y):
    R = np.concatenate([F[y == c] - F[y == c].mean(0) for c in CLASSES])
    return R.T @ R / (len(R) - len(CLASSES))


# ==========================================================================
# THE RULES
# ==========================================================================
class Rules:
    """Fit once with `fit(train, m1)`; `predict(rule, px, plant)` -> classes (script 24's interface)."""

    def fit(self, train, m1):
        from scipy.ndimage import gaussian_filter1d
        from sklearn.mixture import GaussianMixture
        X, y = train["rgb"], train["y"]
        self.train_n = int(len(y))
        lab = S24.lab_cie(X)                         # float32, exactly as script 24
        share = train["counts"] / train["counts"].sum()
        self.log_prior = {"flat": np.zeros(3), "prior": S24.PRIOR_EXP * np.log(share)}
        self.space = {}
        for s, F in (("lab", lab), ("ab", lab[:, 1:])):
            mus = np.stack([F[y == c].mean(0) for c in CLASSES])          # float32, as script 24
            F64 = F.astype(np.float64)
            R = np.concatenate([F64[y == c] - F64[y == c].mean(0) for c in CLASSES])
            self.space[s] = dict(
                mus=mus, var=float((R ** 2).mean()),
                lda=Gauss(F64_means(F64, y), [pooled_covariance(F64, y)] * 3),
                qda=Gauss(F64_means(F64, y), [np.cov(F64[y == c].T) for c in CLASSES]),
                gmm=[GaussianMixture(**S24.GMM_PARAMS).fit(F[y == c]) for c in CLASSES])
        self.gmm5 = [GaussianMixture(**{**S24.GMM_PARAMS, "n_components": 5}).fit(lab[y == c]) for c in CLASSES]

        # M1-referenced rules (same class pixels and fallback threshold as script 24)
        qda = self.space["lab"]["qda"]
        self.m1, self.m1_mu32, self.m1_src = {}, {}, {}
        for plant, (px, labels) in m1.items():
            L1 = S24.lab_cie(px)
            mu32, mus, covs, src = [], [], [], []
            for i, c in enumerate(CLASSES):
                sel = labels == c
                if sel.sum() >= S24.M1_MIN_PX:
                    mu32.append(L1[sel].mean(0))                         # float32, as script 24
                    mus.append(L1[sel].astype(np.float64).mean(0))
                    covs.append(np.cov(L1[sel].astype(np.float64).T))
                    src.append(f"M1 of {plant} ({int(sel.sum())} px)")
                else:
                    mu32.append(self.space["lab"]["mus"][i])
                    mus.append(qda.mu[i])
                    covs.append(np.linalg.inv(qda.prec[i]))
                    src.append(f"pooled training class (M1 had {int(sel.sum())} px)")
            self.m1[plant] = Gauss(mus, covs)
            self.m1_mu32[plant] = np.stack(mu32)
            self.m1_src[plant] = src

        # naive Bayes on H, S, V (OpenCV uint8 channels), Laplace +1, smoothed, normalised
        hsv = cv2.cvtColor(S24._img(X), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        self.nb = np.zeros((3, 3, 256))
        for i, c in enumerate(CLASSES):
            for j, n in enumerate((180, 256, 256)):
                h = np.bincount(hsv[y == c, j], minlength=n)[:n].astype(np.float64) + 1.0
                h = gaussian_filter1d(h, NB_SIGMA, mode="wrap" if j == 0 else "nearest")
                self.nb[i, j, :n] = np.log(h / h.sum())
                self.nb[i, j, n:] = -np.inf

        # one-class: the healthy mixture of the factorial, thresholds on healthy training pixels
        healthy = self.space["lab"]["gmm"][CLASSES.index(GREEN)]
        s_h = healthy.score_samples(lab[y == GREEN])
        self.one_class = {r: float(np.quantile(s_h, a)) for r, a in ONE_CLASS_ALPHA.items()}

        # RBF SVM with more Nystroem components (script 24's subsample, seed and calibration)
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.kernel_approximation import Nystroem
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC
        p = S24.SVM_PARAMS
        rng = np.random.default_rng(S24.TRAIN_SEED)
        sub = np.concatenate([rng.choice(np.flatnonzero(y == c), min(S24.SVM_PER_CLASS, int((y == c).sum())),
                                         replace=False) for c in CLASSES])
        svm = make_pipeline(StandardScaler(),
                            Nystroem(kernel="rbf", gamma=p["gamma"], n_components=SVM_CHECK_COMPONENTS,
                                     random_state=0),
                            LinearSVC(C=p["C"], random_state=0, max_iter=10_000))
        self.svm = CalibratedClassifierCV(svm, method="sigmoid", cv=p["calibration_cv"], ensemble=False).fit(
            S24.hgb_features(X[sub]), y[sub])
        self.svm_w = S24.AV.prior_weights(train["counts"], S24.AV.class_counts(y[sub])) ** S24.PRIOR_EXP
        self.hue_rule = S24.Classifiers()            # the hue rule needs no fitting
        return self

    # --- prediction ----------------------------------------------------------
    def features(self, px):
        px = np.asarray(px, np.uint8).reshape(-1, 3)
        return dict(px=px, lab=S24.lab_cie(px),
                    hsv=cv2.cvtColor(S24._img(px), cv2.COLOR_RGB2HSV).reshape(-1, 3))

    def predict(self, rule, px, plant=None, feats=None):
        f = feats if feats is not None else self.features(px)
        n = len(f["px"])
        out = np.empty(n, np.uint8)
        for a in range(0, n, CHUNK):
            sl = slice(a, a + CHUNK)
            out[sl] = self._predict(rule, {k: v[sl] for k, v in f.items()}, plant)
        return out

    def _predict(self, rule, f, plant):
        lab = f["lab"]
        if rule in FACTORIAL:
            s, m, p = rule.split("_")
            F = lab if s == "lab" else lab[:, 1:]
            sp, lp = self.space[s], self.log_prior[p]
            if m == "centroid":
                d = ((F[:, None, :] - sp["mus"][None, :, :]) ** 2).sum(-1)
                if p == "flat":
                    return CLS[np.argmin(d, axis=1)]          # exactly script 24's `nearest`
                return CLS[np.argmax(-d / (2.0 * sp["var"]) + lp, axis=1)]
            if m in ("lda", "qda"):
                g = sp[m]
                return CLS[np.argmax(np.stack([g.score(F, i, m == "qda") + lp[i] for i in range(3)], 1), 1)]
            return CLS[np.argmax(np.stack([g.score_samples(F) for g in sp["gmm"]], 1) + lp, 1)]
        if rule == "m1_centroid_flat":
            d = ((lab[:, None, :] - self.m1_mu32[plant][None, :, :]) ** 2).sum(-1)
            return CLS[np.argmin(d, axis=1)]
        if rule in ("m1_qda_flat", "m1_qda_prior"):
            g, lp = self.m1[plant], self.log_prior[rule.rsplit("_", 1)[1]]
            return CLS[np.argmax(np.stack([g.score(lab, i) + lp[i] for i in range(3)], 1), 1)]
        if rule in ("nb_hsv_flat", "nb_hsv_prior"):
            h, lp = f["hsv"], self.log_prior[rule.rsplit("_", 1)[1]]
            ll = np.stack([self.nb[i, 0, h[:, 0]] + self.nb[i, 1, h[:, 1]] + self.nb[i, 2, h[:, 2]] + lp[i]
                           for i in range(3)], 1)
            return CLS[np.argmax(ll, 1)]
        if rule in ONE_CLASS_ALPHA:
            healthy = self.space["lab"]["gmm"][CLASSES.index(GREEN)]
            out = np.full(len(lab), GREEN, np.uint8)
            dmg = healthy.score_samples(lab) < self.one_class[rule]
            mus = self.space["lab"]["mus"]
            i_b, i_y = CLASSES.index(BROWN), CLASSES.index(YELLOW)
            closer_b = (((lab[dmg] - mus[i_b]) ** 2).sum(1) <= ((lab[dmg] - mus[i_y]) ** 2).sum(1))
            out[dmg] = np.where(closer_b, BROWN, YELLOW)
            return out
        if rule == "hue_rule_circular":
            out = self.hue_rule.predict("hsv_hue_rule", f["px"])
            out[f["hsv"][:, 0] >= HUE_WRAP] = BROWN
            return out
        if rule == "lab_gmm5_prior":
            return CLS[np.argmax(np.stack([g.score_samples(lab) for g in self.gmm5], 1)
                                 + self.log_prior["prior"], 1)]
        if rule == "rbf_svm_n1000":
            return self.hue_rule._proba_argmax(self.svm, S24.hgb_features(f["px"]), self.svm_w, S24.SVM_CHUNK)
        raise ValueError(f"unknown rule {rule!r}; valid: {RULES}")

    # --- definitions table -------------------------------------------------------
    def definitions(self):
        rows = []

        def add(rule, family, space, model, prior, param, value):
            rows.append(dict(rule=rule, label=label(rule), family=family, space=space, class_model=model,
                             prior=prior, parameter=param, value=value))

        for p in PRIORS:
            for i, c in enumerate(CLASSES):
                add(f"(all {p})", "prior", "", "", p, f"log prior {S24.CLASS_NAMES[c]}",
                    f"{self.log_prior[p][i]:.4f}")
        for s in SPACES:
            sp = self.space[s]
            for m in MODELS:
                for p in PRIORS:
                    r = f"{s}_{m}_{p}"
                    fam = "factorial" + (f" (= {ANCHORS[r]})" if r in ANCHORS else "")
                    for i, c in enumerate(CLASSES):
                        add(r, fam, s, m, p, f"mean {S24.CLASS_NAMES[c]}", ", ".join(f"{v:.2f}" for v in sp["mus"][i]))
                    if m == "centroid":
                        add(r, fam, s, m, p, "pooled variance per axis", f"{sp['var']:.3f}")
                    if m == "gmm":
                        add(r, fam, s, m, p, "mixture", str(S24.GMM_PARAMS))
            add(f"{s}_lda_*", "factorial", s, "lda", "", "pooled covariance (row-major)",
                ", ".join(f"{v:.3f}" for v in np.linalg.inv(sp["lda"].prec[0]).ravel()))
        for plant in sorted(self.m1):
            for i, c in enumerate(CLASSES):
                add("m1_qda_*", "M1-referenced", "lab", "qda", "", f"{plant} {S24.CLASS_NAMES[c]}",
                    f"mean {', '.join(f'{v:.2f}' for v in self.m1[plant].mu[i])} [{self.m1_src[plant][i]}]")
        add("nb_hsv_*", "naive Bayes", "hsv", "per-channel histogram", "",
            "histograms", f"OpenCV H (180 bins, circular), S, V (256 bins); +1 per bin; Gaussian sigma {NB_SIGMA} bins")
        for r, a in ONE_CLASS_ALPHA.items():
            add(r, "one-class", "lab", "healthy mixture", "", "threshold (log-likelihood)",
                f"{self.one_class[r]:.4f} = {a:g} quantile of healthy training pixels")
        add("hue_rule_circular", "check", "hsv", "rule", "", "change", f"OpenCV H >= {HUE_WRAP} -> necrotic")
        add("lab_gmm5_prior", "check", "lab", "gmm", "prior", "mixture", "5 components, otherwise GMM_PARAMS")
        add("rbf_svm_n1000", "check", "9 HGB features", "svm", "prior", "Nystroem components",
            f"{SVM_CHECK_COMPONENTS} (published: {S24.SVM_PARAMS['n_components']}); scored on identity + measured pairs")
        add("(all fitted)", "training", "", "", "", "pixels", f"{self.train_n} (shared capped draw of script 24, seed 0)")
        return rows


def build(verbose=True):
    """Fitted Rules on script 24's training draw and M1 masks."""
    t0 = time.time()
    rules = Rules().fit(S24.training_pixels(verbose=False), S24.m1_samples())
    if verbose:
        print(f"[*] {len(RULES)} decision rules fitted in {time.time() - t0:.0f} s", flush=True)
    return rules


# ==========================================================================
# SEVERITIES UNDER THE DRIFTS OF SCRIPT 25
# ==========================================================================
def photo_severities(rules, cap, G, svm_ids):
    """(len(RULES), P) severities of one photo; NaN where a rule is not scored."""
    lin = S24.srgb_to_linear(cap["px"])
    n = len(cap["px"])
    pert = S24.linear_to_srgb_u8(lin[None, :, :] * G[:, None, :].astype(np.float32)).reshape(-1, 3)
    feats = rules.features(pert)
    out = np.full((len(RULES), len(G)), np.nan)
    for i, r in enumerate(RULES):
        if r == "rbf_svm_n1000":
            rows = (svm_ids[:, None] * n + np.arange(n)[None, :]).ravel()
            cls = rules.predict(r, None, cap["plant"], {k: v[rows] for k, v in feats.items()})
            out[i, svm_ids] = 100.0 * (cls.reshape(len(svm_ids), n) != GREEN).mean(1)
        else:
            cls = rules.predict(r, None, cap["plant"], feats)
            out[i] = 100.0 * (cls.reshape(len(G), n) != GREEN).mean(1)
    return out


def published_kappa(tables, caps, n_pert):
    """{method: (32, P) kappa} and {method: (32,) S} of script 25 (NaN at perturbation 0 replaced by 0)."""
    import pandas as pd
    long = pd.read_csv(tables / "drift_severity_long.csv")
    unp = pd.read_csv(tables / "severity_unperturbed.csv")
    row = {(c["plant"], c["session"]): i for i, c in enumerate(caps)}
    K, S = {}, {}
    for m, g in long.groupby("method"):
        k = np.zeros((len(caps), n_pert))
        k[[row[t] for t in zip(g.plant, g.session)], g.perturbation_id.to_numpy()] = g.kappa.to_numpy()
        K[m] = k
    for m, g in unp.groupby("method"):
        s = np.full(len(caps), np.nan)
        s[[row[t] for t in zip(g.plant, g.session)]] = g.S.to_numpy()
        S[m] = s
    return K, S


# ==========================================================================
# STATISTICS
# ==========================================================================
class Stats:
    """Per-tray sums of every rule, and the same bootstrap tray resamples for all."""

    def __init__(self, K, caps, perts, plants):
        self.plants = plants
        tray = np.array([plants.index(c["plant"]) for c in caps])
        ctrl = [q for q in perts if q["kind"] == "controlled"]
        sel = {"chromatic": [q for q in ctrl if q["family"] in S25.CHROMATIC],
               "exposure": [q for q in ctrl if q["family"] == "exposure"]}
        ids = {k: np.array([q["id"] for q in v]) for k, v in sel.items()}
        dE = {k: np.array([q["ref_dE"] for q in v]) for k, v in sel.items()}
        kinds = {"q95": "measured_pair", "q95_chromatic_only": "measured_pair_chroma",
                 "q95_exposure_only": "measured_pair_exposure"}
        self.num, self.den, self.abs = {}, {}, {}
        for m, k in K.items():
            for b in ("chromatic", "exposure"):
                a = np.abs(k[:, ids[b]])
                self.num[(m, b)] = np.array([(a[tray == t] * dE[b]).sum() for t in range(len(plants))])
                self.den[(m, b)] = np.array([((tray == t).sum() * (dE[b] ** 2)).sum() for t in range(len(plants))])
            for col, kind in kinds.items():
                pid = np.array([q["id"] for q in perts if q["kind"] == kind])
                self.abs[(m, col)] = [np.abs(k[tray == t][:, pid]).ravel() for t in range(len(plants))]
        rng = np.random.default_rng(BOOT_SEED)
        self.draws = [rng.integers(0, len(plants), len(plants)) for _ in range(BOOT)]

    def value(self, m, stat, idx):
        if stat.startswith("beta"):
            b = "exposure" if stat == "beta_exposure" else "chromatic"
            return self.num[(m, b)][idx].sum() / self.den[(m, b)][idx].sum()
        v = np.concatenate([self.abs[(m, stat)][i] for i in idx])
        return np.nan if np.isnan(v).any() else float(np.percentile(v, 95))

    def all(self, m, stat):
        """(point, bootstrap draws, every tray alone)."""
        n = len(self.plants)
        return (self.value(m, stat, np.arange(n)), np.array([self.value(m, stat, d) for d in self.draws]),
                np.array([self.value(m, stat, [i]) for i in range(n)]))


STATS = ("beta", "beta_exposure", "q95", "q95_chromatic_only", "q95_exposure_only")


def contrasts():
    """(factor, cell description, rule A, rule B): B - A changes ONE factor."""
    out = []
    for s in SPACES:
        for m in MODELS:
            out.append(("prior", f"{SPACE_LABEL[s]}, {MODEL_LABEL[m]}", f"{s}_{m}_flat", f"{s}_{m}_prior"))
    for p in PRIORS:
        for m in MODELS:
            out.append(("lightness L* added", f"{MODEL_LABEL[m]}, {PRIOR_LABEL[p]}", f"ab_{m}_{p}", f"lab_{m}_{p}"))
    for s in SPACES:
        for p in PRIORS:
            for a, b in zip(MODELS, MODELS[1:]):
                out.append((f"class model {a} -> {b}", f"{SPACE_LABEL[s]}, {PRIOR_LABEL[p]}",
                            f"{s}_{a}_{p}", f"{s}_{b}_{p}"))
    out += [("M1 rule centroid -> QDA", "M1-referenced, equal priors", "m1_centroid_flat", "m1_qda_flat"),
            ("prior", "M1-referenced QDA", "m1_qda_flat", "m1_qda_prior"),
            ("prior", "naive Bayes HSV", "nb_hsv_flat", "nb_hsv_prior"),
            ("one-class alpha 1 % -> 5 %", "healthy mixture", "one_class_a01", "one_class_a05"),
            ("check", "circular hue", "hsv_hue_rule", "hue_rule_circular"),
            ("check", "5 mixture components", "gaussian_mixture", "lab_gmm5_prior"),
            ("check", "1000 Nystroem components", "rbf_svm", "rbf_svm_n1000")]
    return out


# ==========================================================================
# FIGURE
# ==========================================================================
def figure(drift, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = {r["rule"]: r for r in drift}
    series = [(s, p) for s in SPACES for p in PRIORS]
    colors = dict(zip(series, list(S25.COLORS.values())[:4]))
    markers = dict(zip(series, ("o", "s", "D", "^")))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

    ax = axes[0]
    S25._style(ax)
    for j, (s, p) in enumerate(series):
        for i, m in enumerate(MODELS):
            r = D[f"{s}_{m}_{p}"]
            yy = i + (j - 1.5) * 0.17
            ax.plot([r["q95_ci_low"], r["q95_ci_high"]], [yy, yy], color=colors[(s, p)], lw=2,
                    solid_capstyle="round")
            ax.plot(r["q95"], yy, marker=markers[(s, p)], color=colors[(s, p)], ms=8, markeredgecolor="white",
                    markeredgewidth=1.2, zorder=3, label=f"{SPACE_LABEL[s]}, {PRIOR_LABEL[p]}" if i == 0 else None)
    ax.set_yticks(range(len(MODELS)), [MODEL_LABEL[m] for m in MODELS], fontsize=8.5, color=S25.INK)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Q95 of |κ| over measured floor drifts (points)", fontsize=8.5, color=S25.INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("a  One factor at a time (bars: tray-bootstrap 95 % CI)", fontsize=9.5, loc="left", color=S25.INK)

    ax = axes[1]
    S25._style(ax)
    groups = (("factorial rules", [r for r in FACTORIAL if r not in ANCHORS]),
              ("other new rules", [r for r in OTHERS if r != "m1_centroid_flat"]),
              ("published classifiers", list(S24.METHODS)))
    gcol = dict(zip([g for g, _ in groups], list(S25.COLORS.values())[:3]))
    gmark = dict(zip([g for g, _ in groups], ("o", "s", "D")))
    # selective labels: isolated points only; the dense group gets one call-out
    named = {"m1_centroid": "M1-referenced centroid", "cielab_centroid": "CIELAB centroid",
             "ycbcr_centroid": "YCbCr centroid", "one_class_a05": "one-class, alpha 5 %",
             "gaussian_mixture": "Gaussian mixture", "ab_lda_prior": "a*b* LDA, prior^0.7",
             "lab_lda_prior": "CIELAB LDA, prior^0.7"}
    for g, rules in groups:
        xs = [D[r]["severity_M1_median"] for r in rules]
        ys = [D[r]["q95"] for r in rules]
        ax.scatter(xs, ys, s=46, marker=gmark[g], color=gcol[g], edgecolor="white", linewidth=1.2, zorder=3, label=g)
        for r, x_, y_ in zip(rules, xs, ys):
            if r in named:
                ax.annotate(named[r], (x_, y_), xytext=(6, -3), textcoords="offset points", fontsize=7,
                            color=S25.INK2, va="top" if r in ("ab_lda_prior",) else "bottom")
    cluster = [D[r] for r in ("hsv_hue_rule", "rbf_svm", "hgb_v2", "nb_hsv_prior", "one_class_a01")]
    cx = np.mean([r["severity_M1_median"] for r in cluster])
    cy = np.mean([r["q95"] for r in cluster])
    ax.annotate("hue rule, RBF SVM, HGB,\nnaive Bayes (prior^0.7),\none-class (alpha 1 %)", (cx - 0.6, cy),
                xytext=(-2.0, 6.4), fontsize=7, color=S25.INK2,
                arrowprops=dict(arrowstyle="-", color=S25.INK2, lw=0.6))
    ax.set_xlim(0, max(r["severity_M1_median"] for r in D.values()) * 1.3)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("median severity of the 8 M1 photographs (%)", fontsize=8.5, color=S25.INK)
    ax.set_ylabel("Q95 (points)", fontsize=8.5, color=S25.INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("b  Drift response against the severity each rule gives at M1", fontsize=9.5, loc="left",
                 color=S25.INK)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# ==========================================================================
# MAIN
# ==========================================================================
def r4(x):
    return round(float(x), 4) if np.isfinite(x) else np.nan


def main():
    import pandas as pd
    t0 = time.time()
    tables, figs = paths.rgb_drift("tables"), paths.rgb_drift("figures")
    for name in ("drift_severity_long.csv", "severity_unperturbed.csv", "drift_sensitivity.csv", "mdc95.csv"):
        if not (tables / name).exists():
            raise SystemExit(f"[!] Missing {tables / name}: run 25_drift_sensitivity_mdc.py first")
    rules = build()
    S24.write_csv(tables / "decision_rule_definitions.csv", rules.definitions())

    print("[*] Pixel samples and drifts of script 25 ...", flush=True)
    caps = [S25.measure(rec) for rec in S24.photos()]
    perts, _ = S25.build_perturbations(caps)
    G = np.stack([q["gains"] for q in perts])
    svm_ids = np.array([0] + [q["id"] for q in perts if q["kind"] == "measured_pair"])
    plants = sorted({c["plant"] for c in caps})

    # serial on purpose: OpenCV / numpy crashed (access violation) in a thread pool on this workstation
    print(f"[*] {len(RULES)} rules x {len(caps)} photos x {len(perts)} drifts ...", flush=True)
    sev = []
    for c in caps:
        t1 = time.time()
        sev.append(photo_severities(rules, c, G, svm_ids))
        print(f"    {c['plant']} {c['session']} ({time.time() - t1:.0f} s)", flush=True)
    sev = np.stack(sev, axis=1)                                     # (rules, photos, perturbations)
    K = {r: sev[i] - sev[i][:, :1] for i, r in enumerate(RULES)}
    S0 = {r: sev[i][:, 0] for i, r in enumerate(RULES)}

    # --- anchors: the recomputed published classifiers must be script 25's -----
    K25, S25_ = published_kappa(tables, caps, len(perts))
    for r, m in ANCHORS.items():
        dk = np.nanmax(np.abs(K[r] - K25[m]))
        ds = np.nanmax(np.abs(S0[r] - S25_[m]))
        if dk > 1.5e-3 or ds > 1.5e-3:
            raise SystemExit(f"[!] {r} differs from {m} of script 25 (kappa {dk:.4f}, S {ds:.4f}): re-run script 25")
        print(f"    anchor {r} = {m}: max |diff| kappa {dk:.4f}, S {ds:.4f}", flush=True)
    for m in S24.METHODS:                                          # the seven, from script 25's tables
        K[m], S0[m] = K25[m], S25_[m]

    # --- per-rule numbers ----------------------------------------------------------
    st = Stats(K, caps, perts, plants)
    published = {"beta": ("drift_sensitivity.csv", "beta_chromatic", 5e-4), "q95": ("mdc95.csv", "mdc95", 5e-3)}
    for stat, (name, col, tol) in published.items():
        t = pd.read_csv(tables / name).set_index("method")[col]
        for m in S24.METHODS:
            v = st.value(m, stat, np.arange(len(plants)))
            if abs(v - t[m]) > tol:
                raise SystemExit(f"[!] {stat} of {m}: {v:.4f} here, {t[m]:.4f} in script 25. Re-run script 25")
    m1 = np.array([c["session"] == "M1" for c in caps])
    res, drift = {}, []
    for r in S24.METHODS + RULES:
        fam = ("published (script 25 values, this script's resamples)" if r in S24.METHODS else
               "factorial" if r in FACTORIAL else "check" if r in CHECKS else "other")
        row = {"rule": r, "label": S24.METHOD_LABEL[r] if r in S24.METHODS else label(r), "family": fam,
               "same_as_published": ANCHORS.get(r, "")}
        for stat in STATS:
            point, boot, tray = st.all(r, stat)
            res[(r, stat)] = (point, boot, tray)
            lo, hi = (np.nanpercentile(boot, [2.5, 97.5]) if np.isfinite(boot).any() else (np.nan, np.nan))
            row |= {stat: r4(point), f"{stat}_ci_low": r4(lo), f"{stat}_ci_high": r4(hi)}
        row |= {"severity_M1_median": r4(np.median(S0[r][m1])), "severity_median": r4(np.median(S0[r])),
                "severity_min": r4(S0[r].min()), "severity_max": r4(S0[r].max())}
        drift.append(row)
    S24.write_csv(tables / "decision_rule_drift.csv", drift)
    S24.write_csv(tables / "decision_rule_severity.csv",
                  [{"rule": r, "plant": c["plant"], "session": c["session"], "S": r4(S0[r][i])}
                   for r in RULES for i, c in enumerate(caps)])

    # --- one-factor contrasts (paired) ---------------------------------------------
    rows, by_factor = [], {}
    for factor, cell, a, b in contrasts():
        row = {"factor": factor, "cell": cell, "rule_a": a, "rule_b": b}
        for stat in ("beta", "beta_exposure", "q95"):
            pa, ba, ta = res[(a, stat)]
            pb, bb, tb = res[(b, stat)]
            d = bb - ba
            ok = np.isfinite(d)
            lo, hi = np.percentile(d[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
            row |= {f"{stat}_a": r4(pa), f"{stat}_b": r4(pb), f"{stat}_diff": r4(pb - pa),
                    f"{stat}_diff_ci_low": r4(lo), f"{stat}_diff_ci_high": r4(hi),
                    f"{stat}_trays_b_higher": int((tb > ta).sum()) if np.isfinite(tb - ta).all() else np.nan}
            if a in FACTORIAL and b in FACTORIAL:
                by_factor.setdefault((factor, stat), []).append((pb - pa, d, tb - ta))
        rows.append(row)
    for factor in dict.fromkeys(f for f, *_ in contrasts() if (f, "q95") in by_factor):
        n = len(by_factor[(factor, "q95")])
        row = {"factor": factor, "cell": f"mean of {n} factorial cells", "rule_a": "", "rule_b": ""}
        for stat in ("beta", "beta_exposure", "q95"):
            v = by_factor[(factor, stat)]
            d = np.mean([x[1] for x in v], axis=0)
            t = np.mean([x[2] for x in v], axis=0)
            lo, hi = np.percentile(d, [2.5, 97.5])
            row |= {f"{stat}_a": np.nan, f"{stat}_b": np.nan, f"{stat}_diff": r4(np.mean([x[0] for x in v])),
                    f"{stat}_diff_ci_low": r4(lo), f"{stat}_diff_ci_high": r4(hi),
                    f"{stat}_trays_b_higher": int((t > 0).sum())}
        rows.append(row)
    S24.write_csv(tables / "decision_rule_contrasts.csv", rows)
    figure(drift, figs / "fig_decision_rule_ladder.png")

    # --- summary ---------------------------------------------------------------------
    print(f"\n=== Decision rules (tray-bootstrap 95 % CI) ===\n{'rule':20s} {'beta':>22s} {'expo':>7s} "
          f"{'Q95':>21s} {'S M1':>6s}")
    for r in drift:
        print(f"{r['rule']:20s} {r['beta']:7.3f} [{r['beta_ci_low']:.3f}, {r['beta_ci_high']:.3f}] "
              f"{r['beta_exposure']:7.3f} {r['q95']:6.2f} [{r['q95_ci_low']:5.2f}, {r['q95_ci_high']:5.2f}] "
              f"{r['severity_M1_median']:6.2f}")
    print("\n=== One-factor steps, B - A in Q95 points ===")
    for r in rows:
        print(f"{r['factor']:28s} {r['cell']:42s} {r['q95_diff']:+6.2f} [{r['q95_diff_ci_low']:+.2f}, "
              f"{r['q95_diff_ci_high']:+.2f}] {r['q95_trays_b_higher']}/8")
    print(f"\n[OK] tables in {tables}\n     figure in {figs}\n     {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
