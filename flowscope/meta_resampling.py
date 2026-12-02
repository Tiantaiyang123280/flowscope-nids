"""Read-only three-fold source probabilities and training-only latent oversampling."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from .data import CLASSES,load_development
from .io import read_json,sha256
from .paths import ROOT,ARTIFACTS,RESEARCH,resolve_record_path
from .standard_oof_bank import STUDY as SOURCE_BANK


def read_source_bank(role):
    if role not in ['validation','order_validation']:
        raise ValueError('This screening stage has exactly random and order development roles.')
    assert read_json(RESEARCH/'standard_oof_bank_validation.json')['passed']
    if role=='validation':
        # The uniform-bank study deliberately reuses the original audited random bank.
        # This get_bank branch only reads cached artifacts; it never trains a source.
        from .context_stack_focus import get_bank
        train,val,schema,y,truth,oof,full,paths=get_bank('validation')
        evidence=read_json(RESEARCH/'ensemble_development.json')
        for run_id in evidence['source_run_ids']:
            record=read_json(ARTIFACTS/'runs'/run_id/'run.json')
            assert sha256(resolve_record_path(record['model_path']))==record['model_sha256']
            assert sha256(resolve_record_path(record['prediction_path']))==record['prediction_sha256']
        identity={'source_bank_manifest':str(RESEARCH/'ensemble_development.json'),
                  'source_bank_sha256':sha256(RESEARCH/'ensemble_development.json'),
                  'source_oof_npz_sha256':evidence['oof_sha256'],
                  'source_paths':paths,'source_model_sha256':[sha256(resolve_record_path(p)) for p in paths],
                  'independent_source_verification_sha256':sha256(RESEARCH/'standard_oof_bank_validation.json'),
                  'fold_receipts':[],'new_source_model_fits':0}
        assert not np.intersect1d(train.id.to_numpy(),val.id.to_numpy()).size
        return (train,val,schema,y,truth,np.log(np.clip(oof,1e-8,1)).reshape(len(train),30).astype(np.float32),
                np.log(np.clip(full,1e-8,1)).reshape(len(val),30).astype(np.float32),identity)
    train,val,schema=load_development(role)
    y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
    truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
    folder=SOURCE_BANK/role;metadata=read_json(folder/'bank.json')
    assert metadata['status']=='complete' and len(metadata['source_paths'])==3
    assert not np.intersect1d(train.id.to_numpy(),val.id.to_numpy()).size
    oof=np.zeros((len(train),3,10));full=[];hashes=[];receipts=[]
    for m,path in enumerate(metadata['source_paths']):
        coverage=np.zeros(len(train),dtype=int)
        for fold in range(3):
            place=folder/f'source{m}/fold{fold}'
            receipt=read_json(place/'fit.json');prediction=place/'held.npz'
            assert sha256(prediction)==receipt['predictions_sha256']
            with np.load(prediction) as saved:
                hold=saved['held_indices']
                np.testing.assert_array_equal(saved['source_id'],train.id.to_numpy()[hold])
                np.testing.assert_array_equal(saved['truth'],y[hold])
                oof[hold,m]=saved['probabilities'];coverage[hold]+=1
            receipts.append({'path':str(place/'fit.json'),'sha256':sha256(place/'fit.json'),
                             'prediction_sha256':receipt['predictions_sha256']})
        np.testing.assert_array_equal(coverage,1)
        model_path=resolve_record_path(path);receipt=read_json(model_path.parent/'fit.json')
        assert sha256(model_path)==receipt['model_sha256']
        prediction=model_path.parent/'validation.npz';assert sha256(prediction)==receipt['predictions_sha256']
        with np.load(prediction) as saved:
            np.testing.assert_array_equal(saved['source_id'],val.id.to_numpy())
            np.testing.assert_array_equal(saved['truth'],truth)
            full.append(saved['probabilities'])
        hashes.append(sha256(model_path))
    np.testing.assert_allclose(oof.sum(axis=2),1,rtol=0,atol=1e-6)
    features=np.log(np.clip(oof,1e-8,1)).reshape(len(train),30).astype(np.float32)
    validation_features=np.log(np.clip(np.stack(full,axis=1),1e-8,1)).reshape(len(val),30).astype(np.float32)
    identity={'source_bank_manifest':str(folder/'bank.json'),'source_bank_sha256':sha256(folder/'bank.json'),
              'fold_receipts':receipts,'source_paths':metadata['source_paths'],'source_model_sha256':hashes,
              'new_source_model_fits':0}
    return train,val,schema,y,truth,features,validation_features,identity


def target_counts(y):
    counts=np.bincount(y,minlength=10);ceiling=int(counts.max()*.5);targets={}
    for c,multiple in [(1,4),(2,4),(3,2),(5,2)]:
        target=max(int(counts[c]),min(int(counts[c])*multiple,ceiling))
        if counts[c]>0 and target>counts[c]:targets[c]=target
    return targets


def resample_training(x,y,method,seed=42):
    x=np.ascontiguousarray(x,dtype=np.float32);y=np.asarray(y,dtype=np.int64)
    targets=target_counts(y)
    sampler=None
    if method not in ['none','random','borderline']:
        raise ValueError('Unknown latent training sampler')
    if method!='none' and targets:
        optional=ROOT/'tools/optional/resampling'
        if not (optional/'imblearn/__init__.py').exists():
            raise RuntimeError('Run scripts/setup_resampling_optional.py before this training study.')
        if str(optional) not in sys.path:sys.path.insert(0,str(optional))
        import imblearn
        assert imblearn.__version__=='0.14.2'
        from imblearn.over_sampling import RandomOverSampler,BorderlineSMOTE
        sampler=RandomOverSampler(sampling_strategy=targets,random_state=seed) if method=='random' else BorderlineSMOTE(
            sampling_strategy=targets,random_state=seed,k_neighbors=5,m_neighbors=10,kind='borderline-1')
        with threadpool_limits(limits=4):a,b=sampler.fit_resample(x,y)
    else:a,b=x.copy(),y.copy()
    np.testing.assert_array_equal(a[:len(x)],x);np.testing.assert_array_equal(b[:len(y)],y)
    assert np.isfinite(a).all() and set(b)==set(y)
    metadata={'method':method,'requested_targets':{CLASSES[c]:n for c,n in targets.items()},
              'original_rows':len(y),'resampled_rows':len(b),'original_class_counts':np.bincount(y,minlength=10).tolist(),
              'resampled_class_counts':np.bincount(b,minlength=10).tolist(),
              'danger_training_indices':{str(c):rows.tolist() for c,rows in getattr(sampler,'in_danger_indices',{}).items()}}
    return np.ascontiguousarray(a,dtype=np.float32),np.asarray(b,dtype=np.int64),metadata
