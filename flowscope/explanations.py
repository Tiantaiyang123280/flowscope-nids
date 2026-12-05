"""Real local explanations on the actual supplied flow, without label-based lookup."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .data import CLASSES,CATEGORICAL,load_development
from .paths import DATA
from .course_scenario_model import CourseScenarioBundle
from .io import json_safe
from .modeling import ModelBundle,MinorityExpertBundle,VotingBundle,AdjustedBundle,TemperatureBundle,StackingBundle,features


def raw_explanation_encoding(background,frame,raw):
    """Reversible numeric encoding for permutation masks, not a fitted predictor."""
    probe=features(pd.concat([background,frame],ignore_index=True),raw)
    matrix=np.empty((len(probe),len(raw)),dtype=np.float64);vocab={}
    for i,name in enumerate(raw):
        if name in CATEGORICAL:
            values=list(dict.fromkeys(probe[name].tolist()));vocab[name]=np.asarray(values,dtype=object)
            matrix[:,i]=probe[name].map({v:j for j,v in enumerate(values)}).to_numpy()
        else:matrix[:,i]=probe[name].to_numpy(dtype=np.float64)
    def decode(encoded):
        encoded=np.asarray(encoded,dtype=np.float64);columns={}
        for i,name in enumerate(raw):
            values=encoded[:,i]
            if name in vocab:
                if not np.isfinite(values).all() or not np.equal(values,np.rint(values)).all():raise ValueError('Invalid categorical explanation code')
                codes=values.astype(np.int64)
                if (codes<0).any() or (codes>=len(vocab[name])).any():raise ValueError('Unknown categorical explanation code')
                columns[name]=vocab[name][codes]
            else:columns[name]=values
        return pd.DataFrame(columns,columns=raw)
    return matrix[-len(frame):],matrix[:-len(frame)],decode


def anchors(bundle):
    if isinstance(bundle,ModelBundle):return [bundle] if not bundle.native_categorical else []
    if isinstance(bundle,(MinorityExpertBundle,AdjustedBundle,TemperatureBundle)):return anchors(bundle.base)
    if isinstance(bundle,(VotingBundle,StackingBundle)):
        groups=[anchors(m) for m in bundle.models]
        return [a for group in groups for a in group] if all(groups) else []
    return []


def encoded_probability(bundle,x):
    if isinstance(bundle,ModelBundle):return np.asarray(bundle.estimator.predict_proba(x))
    if isinstance(bundle,MinorityExpertBundle):
        p=encoded_probability(bundle.base,x).copy();indices=np.asarray(bundle.group_indices);original=p[:,indices].copy()
        p[:,indices]=(1-bundle.mix)*original+bundle.mix*original.sum(axis=1,keepdims=True)*bundle.expert.predict_proba(x)
        return p
    if isinstance(bundle,VotingBundle):
        w=np.asarray(bundle.weights if bundle.weights is not None else np.ones(len(bundle.models)),dtype=float);w/=w.sum()
        return sum(weight*encoded_probability(m,x) for weight,m in zip(w,bundle.models))
    if isinstance(bundle,AdjustedBundle):
        p=encoded_probability(bundle.base,x)*np.exp(bundle.bias);return p/p.sum(axis=1,keepdims=True)
    if isinstance(bundle,TemperatureBundle):
        z=np.log(np.clip(encoded_probability(bundle.base,x),1e-12,1))/bundle.temperature;z-=z.max(axis=1,keepdims=True)
        p=np.exp(z);return p/p.sum(axis=1,keepdims=True)
    if isinstance(bundle,StackingBundle):return bundle.meta.predict_proba(np.concatenate([encoded_probability(m,x) for m in bundle.models],axis=1))
    raise ValueError('This compound model has no verified common input representation')


def fitting_background(record):
    if record['evaluation']=='official_test':fit=pd.read_parquet(DATA/'processed/unsw-nb15/official_train.parquet')
    else:fit,_,_=load_development(record.get('development_role',record.get('evaluation','validation')))
    parts=[fit[fit.attack_cat==c].sample(n=min(2,int((fit.attack_cat==c).sum())),random_state=42) for c in CLASSES if (fit.attack_cat==c).any()]
    return pd.concat(parts,ignore_index=True)


def explain_frame(record,bundle,frame,source_id=None):
    if len(frame)!=1:raise ValueError('Explanation requires exactly one input flow')
    probability=bundle.predict_proba(frame)[0];pred=int(probability.argmax())
    truth=frame.attack_cat.iloc[0] if 'attack_cat' in frame else None
    result={'source_id':source_id,'predicted_class':CLASSES[pred],'true_class':truth,'probabilities':dict(zip(CLASSES,probability.tolist())),
            'features':frame[bundle.raw_features].iloc[0].to_dict(),'attributions':[],'explanation_status':'unsupported'}
    module=type(getattr(bundle,'estimator',None)).__module__
    if isinstance(bundle,ModelBundle) and module.startswith(('lightgbm','xgboost','catboost','sklearn.ensemble','sklearn.tree')):
        import shap
        x=bundle.transform(frame);explainer=shap.TreeExplainer(bundle.estimator)
        values=explainer.shap_values(x,check_additivity=False)
        class_index = pred
        if isinstance(bundle, CourseScenarioBundle):
            class_index = int(np.flatnonzero(bundle.estimator.classes_ == pred)[0])
        if isinstance(values,list):values=np.asarray(values[class_index])[0]
        else:
            values=np.asarray(values);values=values[0,:,class_index] if values.ndim==3 else values[0]
        expected=np.asarray(explainer.expected_value).reshape(-1);baseline=float(expected[class_index] if len(expected)>1 else expected[0])
        output='probability' if module.startswith(('sklearn.ensemble','sklearn.tree')) else 'raw_score'
        if output=='probability':model_value=float(probability[pred])
        elif module.startswith('lightgbm'):model_value=float(np.asarray(bundle.estimator.predict(x,raw_score=True)).reshape(-1)[pred])
        elif module.startswith('xgboost'):model_value=float(np.asarray(bundle.estimator.predict(x,output_margin=True)).reshape(-1)[pred])
        else:model_value=float(np.asarray(bundle.estimator.predict(x,prediction_type='RawFormulaVal')).reshape(-1)[pred])
        residual=abs(baseline+float(np.sum(values))-model_value)
        if residual>1e-4+1e-4*abs(model_value):raise ValueError('SHAP contribution sum failed the model-output consistency check')
        names=bundle.feature_names();method='tree_shap';extras={}
    else:
        leaves=anchors(bundle)
        import shap
        bg=fitting_background(record);common=bool(leaves)
        if common:
            anchor=leaves[0];names=anchor.feature_names();probe=pd.concat([bg,frame],ignore_index=True)
            reference=anchor.transform(probe)
            common=all(leaf.feature_names()==names and np.array_equal(leaf.transform(probe),reference) for leaf in leaves)
        if common:
            x=anchor.transform(frame);background=anchor.transform(bg)
            predict=lambda z:encoded_probability(bundle,np.asarray(z,dtype=np.float32));input_space='shared_transformed_features'
        else:
            names=bundle.raw_features;x,background,decode=raw_explanation_encoding(bg,frame,names)
            predict=lambda z:bundle.predict_proba(decode(z));input_space='raw_fields'
        np.testing.assert_allclose(predict(x)[0],probability,rtol=1e-6,atol=1e-8)
        budget=2*x.shape[1]+1
        with threadpool_limits(limits=4):
            explainer=shap.PermutationExplainer(predict,background,feature_names=names,seed=42)
            explanation=explainer(x,max_evals=budget,batch_size=256,silent=True)
        values=np.asarray(explanation.values)[0,:,pred];baseline=float(np.asarray(explanation.base_values)[0,pred]);model_value=float(probability[pred])
        residual=abs(baseline+float(values.sum())-model_value)
        if residual>1e-5:raise ValueError('Permutation SHAP failed the probability-sum consistency check')
        method='permutation_shap';output='probability'
        extras={'input_space':input_space,'background_rows':len(bg),'background_scope':'At most two fitting rows per class, random_state42; no evaluation rows used as background',
                'max_evaluations_per_permutation':budget,'approximation':'One forward/backward feature permutation; Monte Carlo attribution estimate, not causal or conditional feature effects'}
    result.update(attributions=sorted([{'feature':n,'value':float(v)} for n,v in zip(names,values)],key=lambda x:abs(x['value']),reverse=True),
                  explanation_status='complete',method=method,output_space=output,base_value=baseline,model_value=model_value,
                  explanation_units='predicted-class probability contributions' if output=='probability' else 'model raw score contributions',
                  attribution_sum=float(np.sum(values)),additivity_error=residual,**extras)
    return json_safe(result)
