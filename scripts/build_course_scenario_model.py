"""Train a compact teaching model on independent, generated flow statistics."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from flowscope.course_scenario_model import CourseScenarioBundle
from flowscope.data import CLASSES
from flowscope.io import sha256, write_json
from flowscope.modeling import make_preprocessor
from flowscope.paths import ROOT

FEATURES = ["proto", "dur", "spkts", "dpkts", "ct_src_ltm"]
SEED = 2026
MODEL_NAME = "synthetic-pcap-tree.joblib"


def simulated_statistics(seed, rows_per_class):
    """Generate tabular training examples without reading the supplied demo capture."""
    rng = np.random.default_rng(seed)
    n = rows_per_class
    normal_failures = rng.random(n) < .18
    normal = pd.DataFrame({
        "proto": np.where(normal_failures, "tcp", rng.choice(["tcp", "udp", "icmp"], n)),
        "dur": np.where(normal_failures, rng.uniform(.06, 1.1, n), rng.uniform(.005, 2., n)),
        "spkts": np.where(normal_failures, rng.integers(1, 4, n), rng.integers(1, 18, n)),
        "dpkts": np.where(normal_failures, rng.integers(0, 2, n), rng.integers(1, 15, n)),
        "ct_src_ltm": rng.integers(1, 4, n),
    })
    brief = rng.random(n) < .67
    reconnaissance = pd.DataFrame({
        "proto": "tcp",
        "dur": np.where(brief, rng.uniform(.001, .025, n), 0.),
        "spkts": np.ones(n, dtype=int), "dpkts": brief.astype(int),
        "ct_src_ltm": rng.integers(2, 35, n),
    })
    burst = pd.DataFrame({
        "proto": "tcp",
        "dur": rng.uniform(.0002, .028, n), "spkts": rng.integers(2, 12, n),
        "dpkts": np.zeros(n, dtype=int), "ct_src_ltm": rng.integers(1, 30, n),
    })
    label_ids = [CLASSES.index(label) for label in ("Normal", "Reconnaissance", "DoS")]
    return pd.concat([normal, reconnaissance, burst], ignore_index=True)[FEATURES], np.repeat(label_ids, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "demo")
    args = parser.parse_args()
    train, labels = simulated_statistics(SEED, 750)
    validation, truth = simulated_statistics(SEED + 1, 250)
    prep = make_preprocessor(train)
    model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=12, random_state=SEED)
    model.fit(prep.fit_transform(train), labels)
    bundle = CourseScenarioBundle(model, prep, FEATURES.copy())
    predictions = bundle.predict_proba(validation).argmax(axis=1)

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / MODEL_NAME
    joblib.dump(bundle, path, compress=3)
    write_json(args.output / "scenario_model.json", {
        "filename": MODEL_NAME, "sha256": sha256(path), "seed": SEED, "classes": CLASSES,
        "modelled_classes": [CLASSES[i] for i in model.classes_], "features": FEATURES,
        "train_rows": len(train), "validation_rows": len(validation),
        "validation_accuracy": float(accuracy_score(truth, predictions)),
        "validation_macro_f1": float(f1_score(truth, predictions, average="macro")),
        "scope": "Generated statistics with disjoint seeds, no benchmark or demo capture used for training.",
    })


if __name__ == "__main__":
    main()
