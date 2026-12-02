"""Data acquisition, official partition checks, and training-only development split."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
from .paths import DATA, RESEARCH, ensure_dirs

CLASSES = ["Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]
BLOCKED = {"id", "label", "attack_cat", "split", "source_file", "row_id", "flow_id", "src_ip", "dst_ip", "timestamp", "scenario_id"}
CATEGORICAL = ["proto", "service", "state"]
SOURCES = {
    "training": "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/8ad6b19373f143086a66f52b0d6035a6959d83a9/UNSW_NB15_training-set.csv",
    "testing": "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/3eb02c4a0a29866b7abcb5ef77c45cf4fcc8f6b0/train.csv",
}
EXPECTED = {
    "training": {"Normal":56000,"Generic":40000,"Exploits":33393,"Fuzzers":18184,"DoS":12264,"Reconnaissance":10491,"Analysis":2000,"Backdoor":1746,"Shellcode":1133,"Worms":130},
    "testing": {"Normal":37000,"Generic":18871,"Exploits":11132,"Fuzzers":6062,"DoS":4089,"Reconnaissance":3496,"Analysis":677,"Backdoor":583,"Shellcode":378,"Worms":44},
}


def download():
    ensure_dirs()
    raw = DATA / "raw" / "unsw-nb15"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset":"UNSW-NB15", "official_source":"https://research.unsw.edu.au/projects/unsw-nb15-dataset",
                "acquisition":"Public mirrors of predefined CSV partitions; mirror names are NOT used to infer roles.",
                "role_note":"Mireu-Lab/train.csv contains the 82,332-row official TEST partition. Roles are validated by expected counts, class distribution and first-record fingerprints.", "files":{}}
    for role, url in SOURCES.items():
        dst = raw / f"UNSW_NB15_{role}-set.csv"
        if not dst.exists():
            partial = dst.with_suffix(".csv.partial")
            print("Downloading", role, url, flush=True)
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FlowScope academic research"}),timeout=60) as r, partial.open("wb") as f:
                while chunk := r.read(1024 * 1024): f.write(chunk)
            partial.replace(dst)
        h=hashlib.sha256(dst.read_bytes()).hexdigest()
        manifest["files"][role]={"url":url,"path":str(dst),"sha256":h,"bytes":dst.stat().st_size}
        print(role, dst.stat().st_size, h, flush=True)
    (raw / "sources.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest


def prepare():
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from .io import write_json, sha256
    ensure_dirs()
    raw = DATA / "raw" / "unsw-nb15"
    frames={}
    for role in SOURCES:
        p=raw / f"UNSW_NB15_{role}-set.csv"
        if not p.exists(): download()
        df=pd.read_csv(p,encoding="utf-8-sig")
        df["attack_cat"]=df.attack_cat.astype(str).str.strip().replace({"Backdoors":"Backdoor"})
        counts=df.attack_cat.value_counts().to_dict()
        if counts != EXPECTED[role]: raise ValueError(f"Official {role} partition mismatch: {counts}")
        if set(df.attack_cat.unique()) != set(CLASSES): raise ValueError("Unexpected labels")
        if not ((df.attack_cat != "Normal").astype(int) == df.label).all(): raise ValueError("Binary/multiclass label inconsistency")
        frames[role]=df
    train,test=frames["training"],frames["testing"]
    feature_cols=[c for c in train if c not in BLOCKED]
    num=[c for c in feature_cols if c not in CATEGORICAL]
    for df in frames.values():
        df[num]=df[num].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    tr,va=train_test_split(np.arange(len(train)),test_size=0.20,random_state=42,stratify=train.attack_cat)
    path=DATA / "processed" / "unsw-nb15"
    path.mkdir(parents=True,exist_ok=True)
    train.to_parquet(path/"official_train.parquet",index=False)
    test.to_parquet(path/"official_test.parquet",index=False)
    np.savez(path/"development_split.npz",train=tr,validation=va)
    train_hash=pd.util.hash_pandas_object(train[feature_cols],index=False)
    test_hash=pd.util.hash_pandas_object(test[feature_cols],index=False)
    joined=pd.DataFrame({"hash":train_hash,"label":train.attack_cat})
    conflicts=int((joined.groupby("hash").label.nunique()>1).sum())
    train_groups=set(train_hash.to_numpy()[tr]); val_groups=set(train_hash.to_numpy()[va])
    quality={"official_train_rows":len(train),"official_test_rows":len(test),"feature_count":len(feature_cols),
             "categorical_features":CATEGORICAL,"missing_cells":int(train[feature_cols].isna().sum().sum()),
             "training_exact_feature_duplicates":int(train_hash.duplicated().sum()),
             "test_exact_feature_duplicates":int(test_hash.duplicated().sum()),
             "official_overlap_unique_feature_groups":len(set(train_hash)&set(test_hash)),
             "official_test_overlap_rows":int(test_hash.isin(set(train_hash)).sum()),
             "development_overlap_unique_feature_groups":len(train_groups&val_groups),
             "training_conflicting_label_groups":conflicts}
    schema={"version":1,"dataset":"unsw-nb15","task":"10-class classification", "classes":CLASSES,
            "target":"attack_cat","features":feature_cols,"categorical":CATEGORICAL,"numeric":num,
            "forbidden_features":sorted(BLOCKED),"split_policy":"Official 175341/82332 partitions; stratified 80/20 development split inside official training, seed=42",
            "development_train_rows":len(tr),"development_validation_rows":len(va),"split_sha256":sha256(path/"development_split.npz"),
            "source_manifest":json.loads((raw/"sources.json").read_text(encoding="utf-8")),"quality":quality,
            "class_counts":{k:v.attack_cat.value_counts().to_dict() for k,v in frames.items()}}
    write_json(path/"manifest.json",schema)
    write_json(RESEARCH/"data_audit.json",quality)
    print(json.dumps(quality,indent=2),flush=True)
    return schema


def ensure_group_split():
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold
    from .io import read_json, write_json, sha256
    p=DATA/"processed"/"unsw-nb15"
    if (p/"group_development_split.npz").exists():return
    df=pd.read_parquet(p/"official_train.parquet")
    schema=read_json(p/"manifest.json")
    groups=pd.util.hash_pandas_object(df[schema["features"]],index=False).to_numpy()
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    tr,va=next(splitter.split(np.zeros(len(df)),df.attack_cat,groups))
    overlap=len(set(groups[tr])&set(groups[va]))
    if overlap:raise RuntimeError("Group leakage in strict development split")
    if set(df.iloc[tr].attack_cat)!=set(CLASSES) or set(df.iloc[va].attack_cat)!=set(CLASSES):raise RuntimeError("Missing class in grouped split")
    np.savez(p/"group_development_split.npz",train=tr,validation=va)
    write_json(RESEARCH/"group_split_audit.json",{"method":"First fold of StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "group_definition":"Hash of all 42 raw features, excluding id and both labels","train_rows":len(tr),"validation_rows":len(va),
        "overlap_groups":overlap,"train_counts":df.iloc[tr].attack_cat.value_counts().to_dict(),"validation_counts":df.iloc[va].attack_cat.value_counts().to_dict(),
        "split_sha256":sha256(p/"group_development_split.npz"),"official_test_used":False})


def ensure_order_split():
    """Within each class, reserve its final 20% in file order; not a time claim."""
    import numpy as np
    import pandas as pd
    from .io import read_json,write_json,sha256
    p=DATA/'processed/unsw-nb15';file=p/'order_development_split.npz'
    if file.exists():return
    df=pd.read_parquet(p/'official_train.parquet');schema=read_json(p/'manifest.json');fit=[];validation=[]
    for c in CLASSES:
        positions=np.flatnonzero(df.attack_cat.to_numpy()==c);cut=max(1,min(len(positions)-1,int(.8*len(positions))))
        fit.extend(positions[:cut]);validation.extend(positions[cut:])
    fit=np.sort(np.asarray(fit));validation=np.sort(np.asarray(validation))
    if np.intersect1d(fit,validation).size or len(fit)+len(validation)!=len(df):raise ValueError('Invalid order-stratified split')
    groups=pd.util.hash_pandas_object(df[schema['features']],index=False).to_numpy()
    np.savez_compressed(file,train=fit,validation=validation)
    write_json(RESEARCH/'order_split_audit.json',{'method':'First 80% of each class in original file order for fitting, last 20% for validation; chronological order is not established',
        'train_rows':len(fit),'validation_rows':len(validation),'train_counts':df.iloc[fit].attack_cat.value_counts().to_dict(),
        'validation_counts':df.iloc[validation].attack_cat.value_counts().to_dict(),'overlap_indices':0,
        'shared_feature_groups':len(np.intersect1d(np.unique(groups[fit]),np.unique(groups[validation]))),'split_sha256':sha256(file),'official_test_used':False})


def load_development(evaluation="validation"):
    import numpy as np
    import pandas as pd
    from .io import read_json
    p=DATA/"processed"/"unsw-nb15"
    df=pd.read_parquet(p/"official_train.parquet")
    if evaluation=="group_validation":ensure_group_split()
    if evaluation=="order_validation":ensure_order_split()
    names={'group_validation':'group_development_split.npz','order_validation':'order_development_split.npz'}
    idx=np.load(p/names.get(evaluation,'development_split.npz'))
    return df.iloc[idx["train"]].copy(),df.iloc[idx["validation"]].copy(),read_json(p/"manifest.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["download","prepare"])
    action=parser.parse_args().action
    {"download":download,"prepare":prepare}[action]()
