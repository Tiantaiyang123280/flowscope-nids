"""Rebuild the optional teaching model with the existing UNSW development split."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from flowscope.data import CLASSES, load_development
from flowscope.io import sha256, write_json
from flowscope.modeling import ModelBundle, features, make_estimator, make_preprocessor
from flowscope.paths import DATA, ROOT

# Readily observed quantities, with no network identity or approximated history counters.
FIELDS = ["dur", "proto", "spkts", "dpkts", "rate", "sttl", "dttl", "sinpkt", "dinpkt"]
PARAMETERS = {"n_estimators": 64, "num_leaves": 23, "max_depth": 6, "n_jobs": 4}
MODEL_NAME = "unsw-pcap-lightgbm.joblib"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "demo")
    args = parser.parse_args()
    train, validation, _ = load_development()
    columns = features(train, FIELDS)
    preprocessor = make_preprocessor(columns)
    estimator = make_estimator("lightgbm", 42, PARAMETERS)
    y_train = train.attack_cat.map({label: i for i, label in enumerate(CLASSES)}).to_numpy()
    y_validation = validation.attack_cat.map({label: i for i, label in enumerate(CLASSES)}).to_numpy()
    estimator.fit(preprocessor.fit_transform(columns).astype(np.float32), y_train)
    bundle = ModelBundle(estimator, preprocessor, FIELDS.copy())
    predictions = bundle.predict_proba(validation).argmax(axis=1)

    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / MODEL_NAME
    joblib.dump(bundle, model_path, compress=3)
    split_file = DATA / "processed" / "unsw-nb15" / "development_split.npz"
    receipt = {
        "filename": MODEL_NAME,
        "sha256": sha256(model_path),
        "source": "UNSW-NB15 official training partition",
        "split_sha256": sha256(split_file),
        "seed": 42,
        "classes": CLASSES,
        "features": FIELDS,
        "parameters": PARAMETERS,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "development_macro_f1": float(f1_score(
            y_validation, predictions, labels=np.arange(len(CLASSES)), average="macro", zero_division=0)),
    }
    write_json(args.output / "course_model.json", receipt)
    print(f"Demo model saved, development Macro-F1 {receipt['development_macro_f1']:.5f}")


if __name__ == "__main__":
    main()
