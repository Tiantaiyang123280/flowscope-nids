"""CPU-only TCP binary course experiment. Select on development data, evaluate the frozen model once."""
from pathlib import Path
import argparse
import hashlib
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score

ROOT=Path(__file__).resolve().parents[1]
FIELDS=['dur','spkts','dpkts']
GROUPS=[['total'],['spkts','dpkts'],FIELDS,['dur'],['total','dur']]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tcp(df):
    t=df.loc[df.proto.eq('tcp')].copy()
    t['total']=t.spkts+t.dpkts
    return t


def models():
    return {
        'LR':make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        'DT':DecisionTreeClassifier(max_depth=6,min_samples_leaf=25,random_state=42),
        'RF':RandomForestClassifier(n_estimators=64,max_depth=12,min_samples_leaf=5,random_state=42,n_jobs=4)
    }


def evaluate(df,pred):
    y=df.label.astype(int)
    return dict(rows=len(df),matrix=confusion_matrix(y,pred,labels=[0,1]).tolist(),
                macro=float(f1_score(y,pred,average='macro')))


def main(base,out,archive):
    out.mkdir(parents=True,exist_ok=True)
    archive.mkdir(parents=True,exist_ok=True)
    train_path=base/'official_train.parquet'
    split=base/'development_split.npz'
    df=pd.read_parquet(train_path)
    ix=np.load(split)
    assert set(ix['train']).isdisjoint(ix['validation'])
    assert len(set(ix['train'])|set(ix['validation']))==len(df)==175341
    train,val=[tcp(df.iloc[ix[k]]) for k in ('train','validation')]
    scores={}
    evidence=val[['id','label']].copy()
    candidates={}
    for name,model in models().items():
        for fields in (GROUPS if name=='RF' else [FIELDS]):
            key=name+'_'+'_'.join(fields)
            model.fit(train[fields],train.label.astype(int))
            pred=model.predict(val[fields])
            scores[key]=evaluate(val,pred)
            evidence[key]=pred
            if fields==FIELDS:
                candidates[name]=scores[key]['macro']
    evidence.to_csv(archive/'validation.csv',index=False)
    winner=max(candidates,key=candidates.get)
    freeze=dict(task='UNSW-NB15 / TCP / binary', seed=42,trainRows=len(train),validationRows=len(val),
                trainSha=sha(train_path),splitSha=sha(split),scores=scores,winner=winner,fields=FIELDS)
    final=models()[winner]
    full=tcp(df)
    final.fit(full[FIELDS],full.label.astype(int))
    model_path=out/'tcp-detector.joblib'
    joblib.dump(final,model_path,compress=3)
    freeze.update(modelSha=sha(model_path),fitRows=len(full))
    (archive/'frozen.json').write_text(json.dumps(freeze,indent=2),encoding='utf8')
    test_path=base/'official_test.parquet'
    test=tcp(pd.read_parquet(test_path))
    y=joblib.load(model_path).predict(test[FIELDS])
    test[['id','label']].assign(prediction=y).to_csv(archive/'test.csv',index=False)
    freeze.update(test=evaluate(test,y),testSha=sha(test_path))
    (out/'tcp-detector.json').write_text(json.dumps(freeze,indent=2)+'\n',encoding='utf8')
    print(json.dumps(freeze))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('processed',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'demo')
    p.add_argument('--archive',type=Path,default=ROOT/'output/course/results')
    a=p.parse_args()
    main(a.processed,a.out,a.archive)
