"""Bundle the locked five-class models and replay real saved decisions."""

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pyarrow.dataset as ds

from cic_conn5tuple_full_refit_20261202 import FREEZE, RESULT
from cic_published_conn5tuple_20261202 import CLASSES, MANIFEST, TABLE
from predict_cic_conn5tuple_bundle import Detector
from qualify_cic_conn5tuple_public_best_20261202 import RANK
from flowscope.io import read_json, sha256, write_json
from flowscope.paths import ROOT, RESEARCH, resolve_record_path


RECEIPT=RESEARCH/'cic_conn5tuple_bundle_20261202_validation.json'


def package():
    rank=read_json(RANK)
    result=read_json(RESULT)
    frozen=read_json(FREEZE)['specification']
    assert rank['passed'] and rank['result_sha256']==sha256(RESULT)
    assert result['freeze_sha256']==sha256(FREEZE)
    if RECEIPT.exists():
        previous=read_json(RECEIPT)
        assert previous['freeze_sha256']==sha256(FREEZE) and sha256(previous['archive'])==previous['archive_sha256']
        return
    packages=ROOT/'output/model_packages'
    packages.mkdir(exist_ok=True,parents=True)
    filename=packages/f'flowscope-cic2017-conn5tuple-{sha256(FREEZE)[:12]}.zip'
    runtime=ROOT/'tmp'
    runtime.mkdir(exist_ok=True,parents=True)
    fields=read_json(MANIFEST)['feature_fields']
    sample_proof=[]
    with TemporaryDirectory(prefix='cic-conn5tuple-',dir=runtime) as temp:
        directory=Path(temp)
        external_files={}
        weights={}
        for entry in frozen['entries']:
            seed=entry['seed']
            core=resolve_record_path(entry['core']['model'])
            assert sha256(core)==entry['core']['model_sha256']
            core_key=f'models/{seed}/core.json'
            (directory/core_key).parent.mkdir(exist_ok=True,parents=True)
            (directory/core_key).write_bytes(core.read_bytes())
            external_files[core_key]=sha256(core)
            tails=[]
            for specialist in entry['specialists']:
                source=resolve_record_path(specialist['model'])
                assert sha256(source)==specialist['sha256']
                local=f"models/{seed}/specialist-{specialist['seed']}.joblib"
                joblib.dump({'specialist':joblib.load(source)['specialist']},directory/local,compress=2)
                digest=sha256(directory/local)
                tails.append(dict(file=local,sha256=digest,training_seed=specialist['seed']))
                external_files[local]=digest
            weights[str(seed)]=dict(core=dict(file=core_key,sha256=external_files[core_key]),specialists=tails,cutoff=entry['cutoff'])
        write_json(directory/'manifest.json',dict(fields=fields,classes=CLASSES,models=weights,freeze_sha256=sha256(FREEZE),
                                                  source='Corrected CIC-IDS2017 published five-class connection groups'))
        dependency_names=('numpy','pandas','pyarrow','scikit-learn','joblib','xgboost')
        (directory/'requirements.txt').write_text(''.join(f'{name}=={version(name)}\n' for name in dependency_names),encoding='utf-8')
        (directory/'predict.py').write_bytes(Path(__file__).with_name('predict_cic_conn5tuple_bundle.py').read_bytes())
        (directory/'README.md').write_text('# 修正 CIC-IDS2017 五分类模型\n\n安装 `requirements.txt` 后运行 `python predict.py . flows.csv predictions.csv`。输入可为 CSV 或 Parquet，按 `manifest.json` 中的 82 个字段提供流量。可通过 `--partition-seed` 指定 42 至 51。\n',encoding='utf-8')
        for outcome in result['runs']:
            seed=outcome['seed']
            saved=resolve_record_path(outcome['prediction'])
            assert sha256(saved)==outcome['sha256']
            with np.load(saved) as rows:
                labels, decision = rows['truth'],rows['prediction']
                positions=np.unique(np.r_[np.flatnonzero(labels==4),np.linspace(0,len(labels)-1,48,dtype=int)])
                ids=rows['source_row'][positions]
                expected=np.asarray(CLASSES)[decision[positions]]
            table=ds.dataset(TABLE,format='parquet').to_table(filter=ds.field('source_row').isin(ids),columns=['source_row',*fields])
            frame=table.to_pandas().set_index('source_row').loc[ids]
            detector=Detector(directory,seed)
            np.testing.assert_array_equal(detector.predict(frame).prediction,expected)
            sample_proof.append(dict(seed=seed,replayed_rows=len(ids)))
        temporary=filename.with_suffix('.incomplete')
        with ZipFile(temporary,'w',ZIP_DEFLATED) as archive:
            for file in sorted(directory.rglob('*')):
                if file.is_file():
                    archive.write(file,file.relative_to(directory).as_posix())
        with ZipFile(temporary) as archive:
            assert archive.testzip() is None and all(name in archive.namelist() for name in external_files)
        temporary.replace(filename)
    write_json(RECEIPT,dict(passed=True,archive=str(filename),archive_sha256=sha256(filename),archive_bytes=filename.stat().st_size,
                            freeze_sha256=sha256(FREEZE),model_weights=len(external_files),replays=sample_proof,
                            checked_at=datetime.now(timezone.utc).isoformat()))
    print('Verified packaged detector',filename,flush=True)


if __name__=='__main__':
    package()
