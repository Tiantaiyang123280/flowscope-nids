"""Apply the verified CIC voting models to CSV or Parquet feature rows."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .io import read_json, sha256
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

BASE_PLAN = RESEARCH/'cic_author_vote_validation_20261126_plan.json'
FREEZE = RESEARCH/'freezes/cic2017-rebuilt-guarded-20261128.json'
RESULT = RESEARCH/'cic_guarded_first_heldout_20261128.json'
PROOF = RESEARCH/'cic_guarded_first_heldout_20261128_independent_validation.json'
BOT_FREEZE = RESEARCH/'freezes/cic2017-rebuilt-bot-service-20261130.json'
BOT_RESULT = RESEARCH/'cic_bot_service_confirmation_20261130.json'
BOT_PROOF = RESEARCH/'cic_bot_service_confirmation_20261130_independent_validation.json'

VARIANTS = {'equal_vote': '三模型等权投票', 'bot_service': '等权投票＋Bot 专项'}


def asset_path(value):
    parts = str(value).replace('\\','/').split('/')
    if 'artifacts' in parts:
        local = ARTIFACTS.joinpath(*parts[parts.index('artifacts')+1:]).resolve()
        if local.is_relative_to(ARTIFACTS.resolve()) and local.is_file():
            return local
    return resolve_record_path(value)


def verified_scope():
    proof=read_json(PROOF,{})
    if not (proof.get('passed') and FREEZE.is_file() and RESULT.is_file()
            and proof['freeze_sha256']==sha256(FREEZE) and proof['result_sha256']==sha256(RESULT)):
        raise ValueError('暂无已核验的 CIC-IDS2017 模型。')
    freeze=read_json(FREEZE)
    plan=read_json(BASE_PLAN)
    assert freeze['author_plan_sha256']==sha256(BASE_PLAN)
    return freeze, plan


def verified_bot_scope():
    proof = read_json(BOT_PROOF,{})
    if (proof.get('passed') and BOT_FREEZE.is_file() and BOT_RESULT.is_file()
            and proof['freeze_sha256']==sha256(BOT_FREEZE) and proof['result_sha256']==sha256(BOT_RESULT)):
        frozen = read_json(BOT_FREEZE)
        if frozen['previous_freeze_sha256']==sha256(FREEZE):
            return frozen
    return None


def available_variants():
    variants = list(VARIANTS)
    if verified_bot_scope() is None:
        variants.remove('bot_service')
    return [dict(id=name,label=VARIANTS[name]) for name in variants]


def bot_specialist(seed, classes):
    scope = verified_bot_scope()
    if scope is None:
        raise ValueError('暂无已核验的 Bot 专项模型。')
    entry = next(record for record in scope['weights'] if record['seed']==seed)
    path = asset_path(entry['model_path'])
    assert sha256(path)==entry['model_sha256']
    learned = joblib.load(path)
    assert learned['classes']==['BENIGN','Bot']
    np.testing.assert_array_equal(learned['model'].classes_,[0,1])
    pair = [classes.index(name) for name in learned['classes']]
    return learned, pair, scope['confidence'], scope['replacement_weight']


def apply_bot(frame, probability, specialist):
    learned, pair, confidence, weight = specialist
    codes = frame.protocol.to_numpy(dtype=float)*65536 + frame.dst_port.to_numpy(dtype=float)
    matched = np.flatnonzero(np.isin(codes,learned['services']) & np.isin(probability.argmax(1),pair))
    if matched.size:
        routed = frame.iloc[matched][learned['fields']].astype(np.float32)
        q = learned['model'].predict_proba(routed)
        apply = q.max(1)>=confidence
        index = np.ix_(matched[apply],pair)
        before = probability[index]
        probability[index] = (1-weight)*before + weight*before.sum(1,keepdims=True)*q[apply]


def checked_model(seed):
    freeze, plan = verified_scope()
    preprocessing = asset_path(freeze['preprocessor_path'])
    assert sha256(preprocessing)==freeze['preprocessor_sha256']
    prepared=joblib.load(preprocessing)
    assert prepared['features']==plan['features'] and prepared['classes']==plan['classes']
    records=next(entry['weights'] for entry in freeze['seeds'] if entry['seed']==seed)
    models=[]
    for record in records:
        path = asset_path(record['model_path'])
        assert sha256(path)==record['model_sha256']
        estimator=joblib.load(path)
        np.testing.assert_array_equal(estimator.classes_,np.arange(len(prepared['classes'])))
        options={} if record['iteration_limit'] is None else {'num_iteration':record['iteration_limit']}
        models.append((estimator,options))
    return models,prepared


def validate_header(path, features):
    if path.suffix.lower()=='.csv':
        names=pd.read_csv(path,nrows=0).columns.tolist()
    elif path.suffix.lower()=='.parquet':
        with path.open('rb') as stream:
            with pq.ParquetFile(stream) as table:
                names=table.schema_arrow.names
    else:
        raise ValueError('请使用 CSV 或 Parquet 文件。')
    missing=[name for name in features if name not in names]
    if missing:
        raise ValueError('缺少模型输入字段：'+', '.join(missing))


def batches(path,features):
    if path.suffix.lower()=='.csv':
        yield from pd.read_csv(path,usecols=features,chunksize=32768)
    else:
        with path.open('rb') as stream:
            with pq.ParquetFile(stream) as table:
                yield from (batch.to_pandas() for batch in table.iter_batches(batch_size=32768,columns=features))


def predict(source,destination,seed,variant='equal_vote'):
    source,destination=source.resolve(),destination.resolve()
    if source==destination or destination.exists():
        raise ValueError('Choose a new result location.')
    if destination.suffix.lower() not in {'.csv','.parquet'}:
        raise ValueError('Output must end in .csv or .parquet.')
    if variant not in VARIANTS:
        raise ValueError('请选择可用的检测模型。')
    models,prepared=checked_model(seed)
    features,classes=prepared['features'],prepared['classes']
    specialist=bot_specialist(seed,classes) if variant=='bot_service' else None
    validate_header(source, features)
    destination.parent.mkdir(parents=True,exist_ok=True)
    csv=destination.suffix.lower()=='.csv'
    with TemporaryDirectory(dir=destination.parent,prefix='cic-inference-') as temp:
        staging=Path(temp)/destination.name
        writer=None
        processed=0
        try:
            with threadpool_limits(limits=4):
                for frame in batches(source,features):
                    if not len(frame):
                        continue
                    dense=frame[features].astype(np.float64).replace([np.inf,-np.inf],np.nan)
                    valid=prepared['scaler'].transform(prepared['imputer'].transform(dense.to_numpy())).astype(np.float32)
                    p=np.mean([model.predict_proba(valid,**options).astype(np.float64) for model,options in models],axis=0)
                    if specialist is not None:
                        apply_bot(dense,p,specialist)
                    np.testing.assert_allclose(p.sum(1),1.,rtol=0,atol=1e-6)
                    assigned=p.argmax(1)
                    out=pd.DataFrame(p,columns=['probability_'+name for name in classes])
                    out.insert(0,'confidence',p.max(1))
                    out.insert(0,'predicted_class',np.array(classes)[assigned])
                    out.insert(0,'row_number',np.arange(processed,processed+len(frame)))
                    if csv:
                        out.to_csv(staging,index=False,header=processed==0,mode='w' if processed==0 else 'a')
                    else:
                        chunk=pa.Table.from_pandas(out,preserve_index=False)
                        if writer is None:
                            writer=pq.ParquetWriter(staging,chunk.schema,compression='zstd')
                        writer.write_table(chunk)
                    processed+=len(frame)
        finally:
            if writer:
                writer.close()
        if not processed:
            raise ValueError('输入文件中没有流量记录。')
        os.link(staging,destination)
    return processed
