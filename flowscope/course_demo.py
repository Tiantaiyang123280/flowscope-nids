"""Install the bundled teaching capture and model into the active local workspace."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pandas as pd

from . import storage
from .data import CLASSES
from .flow_schema import UNSW_FEATURES
from .io import read_json, sha256, write_json
from .paths import ARTIFACTS, DATA, ROOT, ensure_dirs

RUN_ID = "course-demo-pcap-v2"
DATASET_ID = "course-demo-pcap-v2"
UNSW_RUN_ID = "course-demo-unsw-v2"


def install_model(demo_dir, run_id, label, scope, filename, receipt_filename):
    receipt = read_json(demo_dir / receipt_filename)
    if not receipt or receipt["classes"] != CLASSES:
        raise ValueError("课程演示模型清单缺失或类别契约不匹配")
    source = demo_dir / filename
    if not source.is_file() or sha256(source) != receipt["sha256"]:
        raise ValueError(f"课程演示模型校验失败: {filename}")
    model_path = ARTIFACTS / "models" / f"{run_id}.joblib"
    with TemporaryDirectory(dir=model_path.parent) as scratch:
        staged = Path(scratch) / model_path.name
        shutil.copyfile(source, staged)
        staged.replace(model_path)

    run_path = ARTIFACTS / "runs" / run_id / "run.json"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    # Paths in run and dataset records can be rebased by the platform.
    with TemporaryDirectory(dir=run_path.parent) as scratch:
        staged = Path(scratch) / run_path.name
        write_json(staged, {
            "id": run_id, "model": label, "status": "complete",
            "evaluation": "course_demo", "seed": receipt["seed"], "metrics": {},
            "feature_count": len(receipt["features"]), "model_sha256": receipt["sha256"],
            "model_path": str(model_path), "scope": scope,
        })
        staged.replace(run_path)


def install_demo(demo_dir: Path):
    ensure_dirs()
    install_model(demo_dir, RUN_ID, "仿真流量决策树", "PCAP simulation only",
                  "synthetic-pcap-tree.joblib", "scenario_model.json")
    install_model(demo_dir, UNSW_RUN_ID, "UNSW 跨数据对照 · LightGBM", "UNSW domain-shift demonstration",
                  "unsw-pcap-lightgbm.joblib", "course_model.json")
    sample = pd.read_csv(demo_dir / "sample_flows.csv")
    if list(sample.columns) != UNSW_FEATURES + ["attack_cat"]:
        raise ValueError("课程演示 CSV 字段与上传契约不一致")
    if sample.empty or not sample.attack_cat.isin(CLASSES).all():
        raise ValueError("课程演示 CSV 缺少有效样本或标签")
    target = DATA / "uploads" / f"{DATASET_ID}.parquet"
    with TemporaryDirectory(dir=target.parent) as scratch:
        staged = Path(scratch) / target.name
        sample.to_parquet(staged, index=False, compression="zstd")
        staged.replace(target)

    storage.initialize()
    storage.put_dataset(DATASET_ID, f"课程仿真抓包 · {len(sample)} 条", target, {
        "rows": len(sample), "columns": sample.columns.tolist(), "role": "course_demo",
        "class_counts": sample.attack_cat.value_counts().to_dict(),
        "builtin": False, "sha256": sha256(target), "preferred_run_id": RUN_ID,
    })


if __name__ == "__main__":
    install_demo(ROOT / "demo")
    print("FlowScope course sample and model are ready.")
