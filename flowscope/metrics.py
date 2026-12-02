import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_recall_fscore_support, f1_score, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve, log_loss, matthews_corrcoef)


def _points(x,y,limit=160):
    idx=np.unique(np.linspace(0,len(x)-1,min(limit,len(x))).astype(int))
    return [[float(x[i]),float(y[i])] for i in idx if np.isfinite(x[i]) and np.isfinite(y[i])]


def evaluate(y,proba,classes):
    y=np.asarray(y,dtype=int); proba=np.asarray(proba,dtype=float)
    if proba.shape != (len(y),len(classes)) or not np.isfinite(proba).all():
        raise ValueError("Prediction probabilities must be finite and match the class schema")
    if (proba<0).any() or (proba.sum(axis=1)<=0).any():
        raise ValueError("Invalid probability distribution")
    proba=np.clip(proba,1e-12,1); proba/=proba.sum(axis=1,keepdims=True)
    pred=proba.argmax(axis=1); ids=np.arange(len(classes))
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=ids,zero_division=0)
    cm=confusion_matrix(y,pred,labels=ids)
    normal=(y==0); attack=~normal
    confidence=proba.max(axis=1); correct=pred==y
    bins=[]; ece=0.0
    for left in np.linspace(0,1,16)[:-1]:
        mask=(confidence>=left)&(confidence<left+1/15+1e-12)
        if mask.any():
            acc=float(correct[mask].mean()); conf=float(confidence[mask].mean())
            ece+=float(mask.mean())*abs(acc-conf)
            bins.append({"confidence":conf,"accuracy":acc,"count":int(mask.sum())})
    curves=[]
    for i,name in enumerate(classes):
        truth=y==i
        if truth.any() and (~truth).any():
            fpr,tpr,_=roc_curve(truth,proba[:,i]); precision,recall,_=precision_recall_curve(truth,proba[:,i])
            curves.append({"class":name,"roc":_points(fpr,tpr),"pr":_points(recall,precision),
                           "auc":float(roc_auc_score(truth,proba[:,i])),"ap":float(average_precision_score(truth,proba[:,i]))})
    return {"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,labels=ids,average="macro",zero_division=0)),
            "weighted_f1":float(f1_score(y,pred,labels=ids,average="weighted",zero_division=0)),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),"mcc":float(matthews_corrcoef(y,pred)),
            "attack_recall":float((pred[attack]!=0).mean()) if attack.any() else None,
            "false_positive_rate":float((pred[normal]!=0).mean()) if normal.any() else None,
            "log_loss":float(log_loss(y,proba,labels=ids)),"ece":ece,"rows":len(y),
            "per_class":[{"class":name,"precision":float(p[i]),"recall":float(r[i]),"f1":float(f[i]),"support":int(s[i])} for i,name in enumerate(classes)],
            "confusion_matrix":cm.tolist(),"curves":curves,"calibration":bins}


def paired_bootstrap(y,first,reference,classes,repeats=2000,seed=42):
    rng=np.random.default_rng(seed); ids=np.arange(len(classes)); n=len(y)
    # A confusion-matrix multinomial bootstrap is exactly the iid paired-row
    # bootstrap for this statistic while avoiding large repeated row arrays.
    triples=np.stack([y,first,reference],axis=1).astype(int)
    unique,counts=np.unique(triples,axis=0,return_counts=True)
    def score(cm):
        denom=cm.sum(axis=0)+cm.sum(axis=1)
        return np.divide(2*np.diag(cm),denom,out=np.zeros(len(classes)),where=denom>0).mean()
    diffs=[]
    for _ in range(repeats):
        weights=rng.multinomial(n,counts/n)
        a=np.zeros((len(classes),len(classes))); b=a.copy()
        np.add.at(a,(unique[:,0],unique[:,1]),weights)
        np.add.at(b,(unique[:,0],unique[:,2]),weights)
        diffs.append(score(a)-score(b))
    return {"method":"paired iid row bootstrap; does not account for capture/session dependence", "repeats":repeats,
            "delta_mean":float(np.mean(diffs)),"ci95":[float(x) for x in np.quantile(diffs,[.025,.975])]}


def paired_feature_group_bootstrap(y,first,reference,groups,classes,repeats=2000,seed=42):
    """Resample identical-feature groups together; not a capture/session bootstrap."""
    y=np.asarray(y,dtype=int);first=np.asarray(first,dtype=int);reference=np.asarray(reference,dtype=int)
    _,inverse=np.unique(groups,return_inverse=True);group_count=int(inverse.max())+1
    k=len(classes);rng=np.random.default_rng(seed);diffs=[]
    def score(pred,weights):
        cm=np.bincount(y*k+pred,weights=weights,minlength=k*k).reshape(k,k)
        denom=cm.sum(axis=0)+cm.sum(axis=1)
        return np.divide(2*np.diag(cm),denom,out=np.zeros(k),where=denom>0).mean()
    for _ in range(repeats):
        weights=rng.multinomial(group_count,np.full(group_count,1/group_count))[inverse]
        diffs.append(score(first,weights)-score(reference,weights))
    return {'method':'paired bootstrap of identical-feature hash groups; capture/session dependence remains unmodeled',
            'groups':group_count,'repeats':repeats,'delta_mean':float(np.mean(diffs)),
            'ci95':[float(x) for x in np.quantile(diffs,[.025,.975])]}
