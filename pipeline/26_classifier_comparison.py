"""
26_classifier_comparison.py
===========================
Tray-by-tray (paired) comparison of the seven classifiers of script 24 on the
drift results of script 25. It reads ONLY the tables of script 25: no photo,
mask or model is opened, and nothing of script 25 is changed.

WHY
---
Script 25 gives one interval per classifier. Every classifier was applied to
the same trays and the same drifts, so two intervals can overlap although one
classifier moves more than the other in every single tray. The question "does
B drift more than A?" needs the interval of the DIFFERENCE B - A, computed
inside the same resample of trays. That is what this script does.

THE NUMBERS
-----------
  beta, MDC95      same definitions as script 25 (slope through the origin of
                   |kappa| on the neutral Delta E over the controlled chromatic
                   drifts; 95th percentile of |kappa| over the measured pairs).
                   They are recomputed here and must match its tables.
  paired CI        cluster bootstrap over the 8 trays: BOOT resamples, and the
                   SAME resample for every classifier. Percentile interval of
                   the difference.
  trays_higher     in how many of the 8 trays, taken alone, B exceeds A. It
                   does not depend on the bootstrap.
  change / MDC95   median severity change M1 -> M4 of the trays of one genotype
                   divided by the classifier's MDC95: how far the largest change
                   seen in the study stands above the drift error. It says
                   nothing about accuracy.

READ BEFORE QUOTING
-------------------
EXPLORATORY: the comparison was decided after the results of script 25 were
known. 21 pairs are compared without adjustment for multiplicity, 8 clusters
are few for a percentile bootstrap, and the 96 measured drifts are held fixed.

OUTPUT  outputs/rgb_drift/
  tables/classifier_paired_differences.csv   21 pairs: differences, CIs, trays
  tables/classifier_tray_mdc95.csv           MDC95 and beta of every tray alone
  tables/classifier_change_vs_drift.csv      observed changes against MDC95
  figures/fig_classifier_comparison.png

Usage (from pipeline/):  python 26_classifier_comparison.py     (~1 min)
"""

import importlib.util
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent


def _import(path, name):
    """Loads a numbered script as a module (read only: its main() is not run)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S25 = _import(BASE / "25_drift_sensitivity_mdc.py", "s25")
S24, paths = S25.S24, S25.paths
METHODS, LABEL = S25.METHODS, S25.LABEL

BOOT_SEED = 20261209
BOOT = 5000
FIRST_GROUP = ("hsv_hue_rule", "gaussian_mixture", "rbf_svm", "hgb_v2")


def tray_sums(long, plants):
    """Per classifier: sums for beta and the |kappa| of the measured pairs, by tray."""
    ctrl = long[(long.kind == "controlled") & long.family.isin(S25.CHROMATIC)]
    pair = long[long.kind == "measured_pair"]
    num, den, k = {}, {}, {}
    for m in METHODS:
        c = {p: q for p, q in ctrl[ctrl.method == m].groupby("plant")}
        num[m] = np.array([(c[p].reference_dE * c[p].kappa.abs()).sum() for p in plants])
        den[m] = np.array([(c[p].reference_dE ** 2).sum() for p in plants])
        g = {p: q for p, q in pair[pair.method == m].groupby("plant")}
        k[m] = [g[p].kappa.abs().to_numpy() for p in plants]
    return num, den, k


def check(point, table, column, tol):
    """The recomputed values must be those that script 25 wrote."""
    t = table.set_index("method")[column]
    for m in METHODS:
        if abs(point[m] - t[m]) > tol:
            raise SystemExit(f"[!] {column} of {m}: {point[m]:.4f} here, {t[m]:.4f} in script 25. Re-run script 25")


def figure(order, plants, tray_mdc, mdc, ci, pairs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    draw_trays(axes[0], order, plants, tray_mdc, mdc, ci, LABEL)
    draw_matrix(axes[1], order, pairs, LABEL)
    axes[0].set_title("MDC95 of every tray (grey) and of the eight together", fontsize=9.5, loc="left")
    axes[1].set_title("MDC95 of the row minus the column (points); white = CI includes 0", fontsize=9.5, loc="left")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def draw_trays(ax, order, plants, tray_mdc, mdc, ci, names):
    """One grey line per tray across the classifiers; pooled value and CI in colour."""
    S25._style(ax)
    x = np.arange(len(order))
    for i in range(len(plants)):
        ax.plot(x, [tray_mdc[m][i] for m in order], color="#b5b5b5", lw=0.9, marker="o", ms=2.6, zorder=2,
                label="One tray" if i == 0 else None)
    for j, m in enumerate(order):
        ax.plot([j, j], ci[m], color=S25.COLORS[m], lw=2.2, solid_capstyle="round", zorder=3)
        ax.plot(j, mdc[m], marker=S25.MARKERS[m], color=S25.COLORS[m], ms=8, markeredgecolor="white",
                markeredgewidth=0.9, zorder=4)
    ax.set_xticks(x, [names[m] for m in order], rotation=35, ha="right")
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("MDC95 (severity points)")


def draw_matrix(ax, order, pairs, names, fs=8):
    """Lower triangle of paired differences; pairs whose CI includes 0 are left white."""
    from matplotlib.patches import Rectangle
    n = len(order)
    d = {(r["method_b"], r["method_a"]): r for r in pairs}
    top = max(abs(r["mdc95_diff"]) for r in pairs)
    for i in range(n):
        for j in range(i):
            r = d[(order[i], order[j])]
            resolved = r["mdc95_diff_ci_low"] > 0 or r["mdc95_diff_ci_high"] < 0
            t = 0.12 + 0.60 * abs(r["mdc95_diff"]) / top
            face = tuple(1 - t * (1 - c) for c in (0.145, 0.490, 0.878)) if resolved else "white"
            ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, facecolor=face,
                                                                    edgecolor="#cccccc", lw=0.6))
            ax.text(j, i - 0.12, f"{r['mdc95_diff']:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=fs,
                    color=S25.INK)
            ax.text(j, i + 0.24, f"{r['mdc95_trays_higher']}/8", ha="center", va="center", fontsize=fs - 1.8,
                    color=S25.INK if resolved else S25.INK2)
    ax.set_xlim(-0.5, n - 1.5)
    ax.set_ylim(n - 0.5, 0.5)
    ax.set_xticks(range(n - 1), [names[m] for m in order[:-1]], rotation=35, ha="right")
    ax.set_yticks(range(1, n), [names[m] for m in order[1:]])
    ax.tick_params(length=0, labelsize=fs, colors=S25.INK2)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    tables, figs = paths.rgb_drift("tables"), paths.rgb_drift("figures")
    long = pd.read_csv(tables / "drift_severity_long.csv")
    plants = sorted(long.plant.unique())
    n = len(plants)
    num, den, K = tray_sums(long, plants)

    p95 = lambda m, idx: np.percentile(np.concatenate([K[m][i] for i in idx]), 95)
    beta = {m: num[m].sum() / den[m].sum() for m in METHODS}
    mdc = {m: p95(m, range(n)) for m in METHODS}
    check(beta, pd.read_csv(tables / "drift_sensitivity.csv"), "beta_chromatic", 5e-4)
    check(mdc, pd.read_csv(tables / "mdc95.csv"), "mdc95", 5e-3)

    rng = np.random.default_rng(BOOT_SEED)
    draws = [rng.integers(0, n, n) for _ in range(BOOT)]          # the same trays for every classifier
    bb = {m: np.array([num[m][r].sum() / den[m][r].sum() for r in draws]) for m in METHODS}
    bm = {m: np.array([p95(m, r) for r in draws]) for m in METHODS}
    tb = {m: num[m] / den[m] for m in METHODS}                     # every tray alone
    tm = {m: np.array([p95(m, [i]) for i in range(n)]) for m in METHODS}

    order = sorted(METHODS, key=lambda m: mdc[m])
    pairs = []
    for a, b in combinations(order, 2):
        row = {"method_a": a, "method_b": b,
               "groups": {2: "within first group", 1: "between groups", 0: "within centroid group"}[
                   (a in FIRST_GROUP) + (b in FIRST_GROUP)]}
        for tag, v, boot, tray, d in (("beta", beta, bb, tb, 4), ("mdc95", mdc, bm, tm, 3)):
            lo, hi = np.percentile(boot[b] - boot[a], [2.5, 97.5])
            row |= {f"{tag}_diff": round(v[b] - v[a], d), f"{tag}_diff_ci_low": round(lo, d),
                    f"{tag}_diff_ci_high": round(hi, d), f"{tag}_trays_higher": int((tray[b] > tray[a]).sum())}
        pairs.append(row)
    S24.write_csv(tables / "classifier_paired_differences.csv", pairs)
    S24.write_csv(tables / "classifier_tray_mdc95.csv",
                  [{"method": m, "plant": p, "variety": S24.VARIETY[p], "beta_chromatic": round(tb[m][i], 4),
                    "mdc95": round(tm[m][i], 3)} for m in order for i, p in enumerate(plants)])

    obs = pd.read_csv(tables / "observed_changes_vs_mdc.csv")
    sev = pd.read_csv(tables / "severity_unperturbed.csv")
    rows = []
    for m in order:
        o = obs[obs.method == m]
        whole = o[(o["from"] == "M1") & (o.to == "M4")]
        row = {"method": m, "mdc95": round(mdc[m], 3),
               "severity_M1_median": round(sev[(sev.method == m) & (sev.session == "M1")].S.median(), 2)}
        for v in ("Nacional", "CCN51"):
            c = whole[whole.variety == v].change_pts.median()
            row |= {f"change_M1_M4_median_{v}": round(c, 2), f"change_over_mdc95_{v}": round(c / mdc[m], 2)}
        row |= {"exceed_without_M4": int(o[o.to != "M4"].exceeds_mdc95.sum()), "n_without_M4": int((o.to != "M4").sum()),
                "exceed_with_M4": int(o[o.to == "M4"].exceeds_mdc95.sum()), "n_with_M4": int((o.to == "M4").sum())}
        rows.append(row)
    S24.write_csv(tables / "classifier_change_vs_drift.csv", rows)

    ci = {m: np.percentile(bm[m], [2.5, 97.5]) for m in METHODS}
    figure(order, plants, tm, mdc, ci, pairs, figs / "fig_classifier_comparison.png")

    print("=== Paired differences, B - A (exploratory, unadjusted) ===")
    for r in pairs:
        print(f"{r['method_b']:>16s} - {r['method_a']:<16s} beta {r['beta_diff']:+.3f} [{r['beta_diff_ci_low']:+.3f}, "
              f"{r['beta_diff_ci_high']:+.3f}] {r['beta_trays_higher']}/8   MDC95 {r['mdc95_diff']:+5.2f} "
              f"[{r['mdc95_diff_ci_low']:+.2f}, {r['mdc95_diff_ci_high']:+.2f}] {r['mdc95_trays_higher']}/8")
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\n[OK] tables in {tables}\n     figure in {figs}")


if __name__ == "__main__":
    main()
