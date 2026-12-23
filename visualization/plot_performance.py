"""performance.jpg: read official summaries or explicit metrics, preserve paired bars."""

import argparse
from pathlib import Path
from common import config, fonts, save, ROOT
import performance as engine
import pandas as pd

# Embedded official benchmark results (full test set: Fmax, weighted Fmax, Smin, weighted Smin).
DATA = [{'model': 'DeepGOPlus', 'aspect': 'BP', 'f': 0.4417, 'f_w': 0.3692, 's': 21.2133, 's_w': 26.1523},
 {'model': 'DeepGO-SE', 'aspect': 'BP', 'f': 0.4346, 'f_w': 0.3681, 's': 21.8925, 's_w': 26.7344},
 {'model': 'DPFunc', 'aspect': 'BP', 'f': 0.4182, 'f_w': 0.359, 's': 20.856, 's_w': 25.6196},
 {'model': 'InterLabelGO+', 'aspect': 'BP', 'f': 0.508, 'f_w': 0.44, 's': 19.6259, 's_w': 23.978},
 {'model': 'OntoGAR',
  'aspect': 'BP',
  'f': 0.572300183131516,
  'f_w': 0.5249628358535089,
  's': 17.1133556031401,
  's_w': 21.010891539097102},
 {'model': 'DeepGOPlus', 'aspect': 'CC', 'f': 0.7416, 'f_w': 0.5871, 's': 5.2687, 's_w': 6.8497},
 {'model': 'DeepGO-SE', 'aspect': 'CC', 'f': 0.7455, 'f_w': 0.5956, 's': 5.1531, 's_w': 6.489},
 {'model': 'DPFunc', 'aspect': 'CC', 'f': 0.7356, 'f_w': 0.6214, 's': 4.791, 's_w': 5.4425},
 {'model': 'InterLabelGO+', 'aspect': 'CC', 'f': 0.8199, 'f_w': 0.7334, 's': 3.7192, 's_w': 4.786},
 {'model': 'OntoGAR',
  'aspect': 'CC',
  'f': 0.8254107177755753,
  'f_w': 0.7414808745389486,
  's': 3.6862455419148805,
  's_w': 4.882660721715396},
 {'model': 'DeepGOPlus', 'aspect': 'MF', 'f': 0.6466, 'f_w': 0.5819, 's': 4.8913, 's_w': 8.5483},
 {'model': 'DeepGO-SE', 'aspect': 'MF', 'f': 0.6433, 'f_w': 0.5717, 's': 4.9042, 's_w': 8.4737},
 {'model': 'DPFunc', 'aspect': 'MF', 'f': 0.6675, 'f_w': 0.5947, 's': 4.1057, 's_w': 7.3664},
 {'model': 'InterLabelGO+', 'aspect': 'MF', 'f': 0.7102, 'f_w': 0.6412, 's': 3.7786, 's_w': 7.0447},
 {'model': 'OntoGAR',
  'aspect': 'MF',
  'f': 0.7226905531513071,
  'f_w': 0.6556372645580832,
  's': 3.749394202941475,
  's_w': 6.805783856872036}]

# Supplied figure labels, four decimals. Columns: Fmax, weighted Fmax, Smin, weighted Smin.
# OntoGAR scores are loaded from its actual overall evaluation output.
BASELINE_VALUES = {
    "DeepGOPlus": {
        "BP": (0.4417, 0.3692, 21.2133, 26.1523),
        "CC": (0.7416, 0.5871, 5.2687, 6.8497),
        "MF": (0.6466, 0.5819, 4.8913, 8.5483),
    },
    "DeepGO-SE": {
        "BP": (0.4346, 0.3681, 21.8925, 26.7344),
        "CC": (0.7455, 0.5956, 5.1531, 6.489),
        "MF": (0.6433, 0.5717, 4.9042, 8.4737),
    },
    "DPFunc": {
        "BP": (0.4182, 0.359, 20.856, 25.6196),
        "CC": (0.7356, 0.6214, 4.791, 5.4425),
        "MF": (0.6675, 0.5947, 4.1057, 7.3664),
    },
    "InterLabelGO+": {
        "BP": (0.508, 0.44, 19.6259, 23.978),
        "CC": (0.8199, 0.7334, 3.7192, 4.786),
        "MF": (0.7102, 0.6412, 3.7786, 7.0447),
    },
}


def fixed_records(ontogar_metrics):
    records = [
        dict(model=model, aspect=aspect, **dict(zip(("f", "f_w", "s", "s_w"), values)))
        for model, aspects in BASELINE_VALUES.items()
        for aspect, values in aspects.items()
    ]
    data = pd.read_csv(ontogar_metrics, sep="\t", float_precision="round_trip")
    if "model" in data:
        data = data[data.model.isin(["OntoGAR", "Onto_alignment"])]
    if "bin" in data:
        data = data[data.bin.eq("all")]
    aspect_column = "aspect" if "aspect" in data else "namespace"
    metric_column = "official_metric" if "official_metric" in data else "metric"
    aliases = {
        "biological_process": "BP",
        "cellular_component": "CC",
        "molecular_function": "MF",
    }
    metrics = {
        "f": "f",
        "f_w": "f_w",
        "s": "s",
        "s_w": "s_w",
        "fmax": "f",
        "weighted_fmax": "f_w",
        "unweighted_smin": "s",
        "weighted_smin": "s_w",
    }
    values = {}
    for row in data.to_dict("records"):
        metric = metrics.get(row[metric_column])
        if metric is None:
            continue
        aspect = aliases.get(row[aspect_column], row[aspect_column])
        key = aspect, metric
        if key in values:
            raise ValueError("Duplicate OntoGAR aspect/metric: " + str(key))
        values[key] = float(row["value"])
    if set(values) != {
        (a, m) for a in ("BP", "CC", "MF") for m in ("f", "f_w", "s", "s_w")
    }:
        raise ValueError(
            "OntoGAR requires BP/CC/MF with official f, f_w, s, s_w; do not use homology subset metrics"
        )
    records += [
        dict(
            model="OntoGAR",
            aspect=a,
            **{m: values[a, m] for m in ("f", "f_w", "s", "s_w")}
        )
        for a in ("BP", "CC", "MF")
    ]
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--config", type=Path)
    inputs.add_argument(
        "--ontogar-metrics",
        type=Path,
        help="OntoGAR overall official summary; baseline values are embedded",
    )
    p.add_argument("--output", type=Path, default=ROOT / "outputs/performance")
    p.add_argument("--dpi", type=int, default=300)
    a = p.parse_args()
    c = (
        config(a.config)
        if a.config
        else (
            {"records": fixed_records(a.ontogar_metrics)}
            if a.ontogar_metrics
            else {"records": DATA}
        )
    )
    rows = list(c.get("records", []))
    for m in c.get("models", []):
        d = pd.read_csv(m["metrics"], sep="\t")
        for ns, g in d.groupby("namespace"):
            aspect = {
                "biological_process": "BP",
                "cellular_component": "CC",
                "molecular_function": "MF",
            }.get(ns, ns)
            rows.append(
                dict(model=m["name"], aspect=aspect, **dict(zip(g.metric, g.value)))
            )
    d = pd.DataFrame(rows)
    if not {"model", "aspect", "f", "f_w", "s", "s_w"} <= set(d):
        raise ValueError("Provide all six metric columns; see configs/performance.json")
    if d.duplicated(["model", "aspect"]).any():
        raise ValueError("Duplicate model/aspect")
    models = list(dict.fromkeys(d.model))
    engine.METHODS = models
    if not models:
        raise ValueError("Provide at least one model")
    for metric in ("f", "f_w", "s", "s_w"):
        values = pd.to_numeric(d[metric], errors="raise")
        if (
            not __import__("numpy").isfinite(values).all()
            or (values < 0).any()
            or (metric.startswith("f") and (values > 1).any())
        ):
            raise ValueError("Invalid metric " + metric)
    for aspect in ("BP", "CC", "MF"):
        g = d[d.aspect == aspect].set_index("model").loc[models]
        engine.SCORES_F[aspect] = g[["f", "f_w"]].values.tolist()
        engine.SCORES_S[aspect] = g[["s", "s_w"]].values.tolist()
    # Expand scales for new results, keeping the original reference limits otherwise.
    engine.S_LIMITS = [
        (max(lim, float(d[d.aspect == asp][["s", "s_w"]].max().max()) * 1.13), ticks)
        for asp, (lim, ticks) in zip(("BP", "CC", "MF"), engine.S_LIMITS)
    ]
    fonts()
    save(engine.make_figure(), a.output, "performance", a.dpi)
    d.to_csv(a.output / "plotted_values.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
