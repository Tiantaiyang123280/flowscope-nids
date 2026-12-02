"""Exact-feature label ambiguity, with a relaxed deterministic Macro-F1 bound.

The bound applies only to the inspected finite records and input equivalence.
It does not constrain predictors using other context, fields, or partitions.
"""
import argparse
import numpy as np
import pandas as pd
from .paths import DATA,RESEARCH
from .data import CLASSES
from .io import read_json,write_json,sha256


def independent_f1_bounds(counts):
    counts=np.asarray(counts,dtype=np.int64)
    if counts.ndim!=2 or (counts<0).any() or (counts.sum(axis=1)==0).any():raise ValueError('Positive-size nonnegative group counts required')
    sizes=counts.sum(axis=1);out=[]
    for c in range(counts.shape[1]):
        positive=counts[:,c];support=positive.sum()
        if not support:out.append(0.);continue
        order=np.argsort(-positive/sizes,kind='stable')
        f1=2*np.cumsum(positive[order])/(np.cumsum(sizes[order])+support)
        out.append(float(f1.max()))
    return out


def audit(split='train'):
    schema=read_json(DATA/'processed/unsw-nb15/manifest.json')
    source=DATA/'processed/unsw-nb15'/f'official_{split}.parquet'
    confirmation=read_json(RESEARCH/'official_confirmation.json')
    if split=='test':
        if not confirmation:raise ValueError('Post-evaluation test diagnostics require a complete frozen cohort')
        freeze=read_json(confirmation['freeze_path'])
        if sha256(source)!=freeze['processed_checksums']['test']:raise ValueError('Test data differs from the frozen cohort')
    frame=pd.read_parquet(source)
    # Exact pandas equality grouping, avoiding any reliance on 64-bit hash collisions.
    groups=frame.groupby(schema['features'],dropna=False,sort=False,observed=True).ngroup()
    counts=pd.crosstab(groups,frame.attack_cat).reindex(columns=CLASSES,fill_value=0)
    mixed=(counts>0).sum(axis=1)>1;mixed_rows=groups.isin(counts.index[mixed])
    bounds=independent_f1_bounds(counts.to_numpy());classes=[]
    for c,bound in zip(CLASSES,bounds):
        mask=frame.attack_cat==c
        classes.append({'class':c,'support':int(mask.sum()),'rows_in_conflicting_groups':int((mask&mixed_rows).sum()),
                        'conflicting_group_row_fraction':float((mask&mixed_rows).sum()/mask.sum()),'independent_binary_f1_upper_bound':bound})
    result={'partition':split,'rows':len(frame),'input_features':schema['features'],'group_method':'Exact equality of the 42 predictive fields in the current parsed/normalized representation; missing values grouped together',
            'source_sha256':sha256(source),'feature_groups':len(counts),'conflicting_groups':int(mixed.sum()),'per_class':classes,
            'deterministic_accuracy_upper_bound_on_these_records':float(counts.max(axis=1).sum()/len(frame)),
            'relaxed_macro_f1_upper_bound_on_these_records':float(np.mean(bounds)),
            'proof':'For one class and selected feature groups A: F1=2*sum_A(class_count)/(sum_A(group_size)+class_support). An optimum is a prefix of groups sorted by class fraction. Independently optimizing each class relaxes mutually exclusive class predictions, hence the mean is an upper bound.',
            'scope':'Finite inspected partition, deterministic predictions from the declared current parsed/normalized 42 fields only. Numeric parsing and missing-value normalization may merge distinctions present in source text. Not an out-of-sample bound, not a claim about extra fields/context, and not itself a model score.',
            'official_test_used':split=='test','cohort_id':confirmation['cohort_id'] if split=='test' else None,'used_for_model_fitting':False}
    write_json(RESEARCH/f'exact_feature_ambiguity_{split}.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['train','test'],default='train');a=p.parse_args()
    r=audit(a.split);print({k:r[k] for k in ['partition','rows','conflicting_groups','relaxed_macro_f1_upper_bound_on_these_records']})
