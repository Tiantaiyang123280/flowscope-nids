"""Run the packaged five-class detector on a local flow CSV or Parquet file."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from xgboost import XGBClassifier


def verified_file(directory, record):
    path = (directory / record['file']).resolve(strict=True)
    if not path.is_relative_to(directory.resolve()):
        raise ValueError('Model path leaves the specified package')
    with path.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    if checksum != record['sha256']:
        raise ValueError(f'Model hash mismatch for {path.name}')
    return path


class Detector:
    def __init__(self, bundle, seed):
        manifest = json.loads((bundle/'manifest.json').read_text(encoding='utf-8'))
        self.classes = np.asarray(manifest['classes'])
        self.fields = manifest['fields']
        spec = manifest['models'].get(str(seed))
        if spec is None:
            raise ValueError(f'Unknown partition seed {seed}')
        self.cutoff = spec['cutoff']
        self.core = XGBClassifier(n_jobs=4)
        self.core.load_model(verified_file(bundle,spec['core']))
        self.specialists = [joblib.load(verified_file(bundle,item))['specialist'] for item in spec['specialists']]

    def predict(self, frame):
        missing = [name for name in self.fields if name not in frame.columns]
        if missing:
            raise ValueError(f'Missing required fields {missing}')
        values = frame[self.fields].apply(pd.to_numeric,errors='raise').to_numpy(dtype=np.float32,copy=True)
        values[~np.isfinite(values)] = 0.
        before = self.core.predict(values)
        scores = np.mean([model.predict_proba(values)[:,1] for model in self.specialists],axis=0)
        after = before if self.cutoff is None else np.where(scores>=self.cutoff,len(self.classes)-1,before)
        return pd.DataFrame({'prediction':self.classes[after], 'core_prediction':self.classes[before], 'u2r_score':scores})


def run(bundle, seed, path, output):
    detector = Detector(bundle,seed)
    suffix = path.suffix.lower()
    if suffix == '.csv':
        chunks = pd.read_csv(path,chunksize=50000)
    elif suffix == '.parquet':
        chunks = (batch.to_pandas() for batch in pq.ParquetFile(path).iter_batches(batch_size=50000))
    else:
        raise ValueError('Flow input must be CSV or Parquet')
    partial = output.with_name(output.name+'.partial')
    if output.exists():
        raise FileExistsError(output)
    stream = partial.open('x',encoding='utf-8',newline='')
    try:
        with stream:
            first = True
            for frame in chunks:
                if len(frame):
                    detector.predict(frame).to_csv(stream,index=False,header=first)
                    first = False
            if first:
                raise ValueError('Flow input contains no records')
        partial.rename(output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


if __name__ == '__main__':
    option=argparse.ArgumentParser(description=__doc__)
    option.add_argument('bundle',type=Path)
    option.add_argument('input',type=Path)
    option.add_argument('output',type=Path)
    option.add_argument('--partition-seed',type=int,default=42)
    args=option.parse_args()
    run(args.bundle,args.partition_seed,args.input,args.output)
