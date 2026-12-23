"""Fixed-model sensitivity checks for the RGB paper. Run after scripts 24-27.

Omissions remove recipients and gain sources, including both gain endpoints.
The tests condition on the archived training, M1 references and pixel draws.
Reference transfer compares median colours of changing pixel populations.
"""
import importlib.util
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import paths


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


drift = _import(paths.BASE / "25_drift_sensitivity_mdc.py", "drift")
TABLES = paths.rgb_drift("tables")
CENTROIDS = {"m1_centroid", "ycbcr_centroid", "cielab_centroid"}


def scenarios(data):
    for column in ("session", "plant"):
        for value in sorted(data[column].unique()):
            recipient = data[column] != value
            if column == "session":
                source = (data.start != value) & (data.end != value)
            else:
                source = data.source != value
            for scope, keep in (("both", recipient & source), ("recipients", recipient), ("gains", source)):
                yield column, value, scope, data.loc[keep]
    forward = data.start < data.end
    aligned = (data.source == data.plant) & (data.start == data.session)
    yield "comparison", "forward", "both", data[forward]
    yield "comparison", "aligned", "both", data[aligned]
    yield "comparison", "aligned_forward", "both", data[aligned & forward]
    yield "comparison", "different_trays", "both", data[data.source != data.plant]
    other = sorted(data.plant.unique())[4:]
    yield "comparison", "trays_5_to_8", "both", data[data.source.isin(other) & data.plant.isin(other)]


def exclusion_tables():
    gains = pd.read_csv(TABLES / "drift_perturbations.csv").query("kind == 'measured_pair'").copy()
    gains[["start", "end"]] = gains.pair_or_session.str.split("->", expand=True)
    gains = gains.rename(columns={"plant": "source", "id": "perturbation_id"})
    sessions = set(drift.SESSION_ORDER)
    trays = {photo["plant"] for photo in drift.S24.photos()}
    expected = {(p, a, b) for p in trays for a in sessions for b in sessions if a != b}
    if len(gains) != 96 or set(zip(gains.source, gains.start, gains.end)) != expected:
        raise ValueError("Incomplete or duplicate floor gain pairs")
    long = pd.read_csv(TABLES / "drift_severity_long.csv").query("kind == 'measured_pair'")
    keys = ["plant", "session", "method", "perturbation_id"]
    index = pd.MultiIndex.from_product([sorted(trays), sorted(sessions), drift.METHODS,
                                        gains.perturbation_id], names=keys)
    if not long.set_index(keys).index.sort_values().equals(index.sort_values()) or not np.isfinite(long.kappa).all():
        raise ValueError("Expected 32 photographs x 7 methods x 96 gains")
    data = long[keys + ["kappa"]].merge(gains, on="perturbation_id", validate="many_to_one")
    data["absolute"] = data.kappa.abs()
    baseline = data.groupby("method").absolute.quantile(.95)
    archived = pd.read_csv(TABLES / "mdc95.csv").set_index("method").mdc95
    np.testing.assert_allclose(baseline, archived.loc[baseline.index], atol=.00051, rtol=0)
    results, gaps = [], []
    for factor, omitted, scope, sample in [("baseline", "none", "both", data), *scenarios(data)]:
        info = dict(factor=factor, value=omitted, scope=scope,
                    photos=len(sample[["plant", "session"]].drop_duplicates()),
                    gains=sample.perturbation_id.nunique(), responses_per_method=len(sample) // 7)
        if factor in ("session", "plant") and len(sample) != info["photos"] * info["gains"] * 7:
            raise ValueError(f"Incomplete exclusion: {info}")
        grouped = sample.groupby("method").absolute
        q95 = grouped.quantile(.95)
        for method, median in grouped.median().items():
            results.append(dict(**info, method=method, median_abs_pp=median, q95_pp=q95[method],
                                change_from_pooled_pp=q95[method] - baseline[method]))
        centroids = q95[q95.index.isin(CENTROIDS)]
        others = q95.drop(index=centroids.index)
        gaps.append(dict(**info, max_other_pp=others.max(), min_centroid_pp=centroids.min(),
                         gap_pp=centroids.min() - others.max(), hgb_q95_pp=q95["hgb_v2"]))
    return pd.DataFrame(results), pd.DataFrame(gaps)


def reference_colours():
    """Split the selected component at its median column and median row."""
    archived = pd.read_csv(TABLES / "capture_colour_drift.csv").set_index(["plant", "session"])
    colours, regions = {}, []
    for rec in drift.S24.photos():
        key = rec["plant"], rec["session"]
        image, mask, crop = drift.S24.load_capture(rec)
        del crop
        floor, tarp = drift.reference_masks(image, mask > 0)
        y, x = np.nonzero(floor)
        pixels = image[y, x]
        left, top = x <= np.median(x), y <= np.median(y)
        parts = {"floor": pixels, "left": pixels[left], "right": pixels[~left],
                 "top": pixels[top], "bottom": pixels[~top], "tarp": image[tarp]}
        colours[key] = {}
        for region, sample in parts.items():
            if len(sample) < drift.MIN_REF_PX:
                raise ValueError(f"Insufficient {region} area in {key}")
            rgb = drift.median_linear(sample)
            if not np.all(rgb > 0):
                raise ValueError(f"Zero channel in {key} {region}")
            colours[key][region] = rgb
            regions.append(dict(plant=key[0], session=key[1], region=region, pixels=len(sample),
                                linear_R=rgb[0], linear_G=rgb[1], linear_B=rgb[2]))
        for target, selected in (("healthy_leaf", mask == drift.GREEN), ("leaf", mask > 0)):
            colours[key][target] = drift.median_linear(image[selected])
        for name, prefix in (("floor", "neutral"), ("healthy_leaf", "healthy_leaf"), ("leaf", "leaf")):
            recorded = archived.loc[key, [f"{prefix}_{c}" for c in "Lab"]].to_numpy(float)
            np.testing.assert_allclose(drift.lab1(colours[key][name]), recorded, rtol=0, atol=.006)
        print(rec["photo"], flush=True)
    return colours, pd.DataFrame(regions)


def transfer_tables(colours):
    """Evaluate all forward pairs, keeping the M1 contrasts identifiable."""
    trays = sorted({p for p, _ in colours})
    rows = []
    for a, b in combinations(drift.SESSION_ORDER, 2):
        floor_gains = {p: colours[p, b]["floor"] / colours[p, a]["floor"] for p in trays}
        for p in trays:
            start, end = colours[p, a], colours[p, b]
            gains = {k: end[k] / start[k] for k in ("floor", "left", "right", "top", "bottom", "tarp")}
            gains["other_trays"] = np.median([v for t, v in floor_gains.items() if t != p], axis=0)
            gains["common_only"] = np.full(3, np.exp(np.log(gains["floor"]).mean()))
            for target in ("healthy_leaf", "leaf"):
                initial, actual = drift.lab1(start[target]), drift.lab1(end[target])
                for source, gain in gains.items():
                    predicted = drift.lab1(np.clip(start[target] * gain, 0, 1))
                    row = dict(plant=p, start=a, end=b, target=target, source=source)
                    for metric, axis in (("dE", slice(None)), ("ab", slice(1, 3)), ("L", slice(0, 1))):
                        before = np.linalg.norm((initial - actual)[axis])
                        after = np.linalg.norm((predicted - actual)[axis])
                        row.update({f"initial_{metric}": before, f"residual_{metric}": after,
                                    f"reduction_{metric}": before - after})
                    rows.append(row)
    detail = pd.DataFrame(rows)
    summary = []
    for (target, source), subset in detail.groupby(["target", "source"]):
        m1 = subset[subset.start == "M1"]
        for pairs, sample in (("from_M1", m1), ("early_from_M1", m1[m1.end != "M4"]),
                              ("M1_to_M4", m1[m1.end == "M4"]), ("all_forward", subset)):
            for metric in ("dE", "ab", "L"):
                reduction = sample[f"reduction_{metric}"]
                summary.append(dict(target=target, source=source, pairs=pairs, metric=metric,
                                    n=len(sample), improved=int((reduction > 0).sum()),
                                    initial_median=sample[f"initial_{metric}"].median(),
                                    residual_median=sample[f"residual_{metric}"].median(),
                                    paired_reduction_median=reduction.median(),
                                    trays_positive_median=int((reduction.groupby(sample.plant).median() > 0).sum())))
    return detail, pd.DataFrame(summary)


def main():
    results, gaps = exclusion_tables()
    colours, regions = reference_colours()
    detail, transfer = transfer_tables(colours)
    outputs = {"rgb_exclusions": results, "rgb_group_gaps": gaps, "reference_regions": regions,
               "reference_transfer": detail, "reference_transfer_summary": transfer}
    with TemporaryDirectory(dir=TABLES) as work:
        for name, table in outputs.items():
            table.to_csv(Path(work) / f"{name}.csv", index=False, float_format="%.8f", lineterminator="\n")
        for name in outputs:
            filename = f"{name}.csv"
            (Path(work) / filename).replace(TABLES / filename)


if __name__ == "__main__":
    main()
