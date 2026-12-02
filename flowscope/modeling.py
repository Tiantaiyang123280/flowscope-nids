from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from .data import CLASSES, CATEGORICAL


def load_bundle(path):
    import joblib
    from .paths import resolve_record_path
    resolved=resolve_record_path(path)
    if not resolved.exists():raise ValueError('模型文件不可用，请恢复模型包或重新训练。')
    return joblib.load(resolved)


def input_feature_counts(bundle):
    """Selected raw/engineered columns before encoding, per ensemble component."""
    if hasattr(bundle,'models'):
        return [n for child in bundle.models for n in input_feature_counts(child)]
    if hasattr(bundle,'base'):return input_feature_counts(bundle.base)
    selected=getattr(bundle,'selected',None)
    return [len(selected) if selected else len(bundle.raw_features)+(13 if getattr(bundle,'engineered',False) else 0)]


@dataclass
class KernelBundle:
    preprocessor:object
    mapping:object
    estimator:object
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=False
    metadata:dict=field(default_factory=dict)
    stable_float64_mapping:bool=False

    def predict_proba(self,frame):
        x=self.preprocessor.transform(features(frame,self.raw_features,False))
        mapping_dtype=np.float64 if self.stable_float64_mapping else np.float32
        representation=self.mapping.transform(np.asarray(x,dtype=mapping_dtype)).astype(np.float32)
        return np.asarray(self.estimator.predict_proba(representation),dtype=float)


def log_numeric(x): return np.sign(x)*np.log1p(np.abs(x))


def features(frame, raw_columns, engineered=False):
    missing=[c for c in raw_columns if c not in frame]
    if missing: raise ValueError("缺少模型要求的特征列："+", ".join(missing))
    out=frame[raw_columns].copy()
    for c in raw_columns:
        if c in CATEGORICAL: out[c]=out[c].fillna("__MISSING__").astype(str)
        else: out[c]=pd.to_numeric(out[c],errors="coerce").replace([np.inf,-np.inf],np.nan)
    if engineered:
        def v(c): return out[c].fillna(0).clip(lower=0)
        out["fe_byte_asymmetry"]=(v("sbytes")-v("dbytes"))/(v("sbytes")+v("dbytes")+1)
        out["fe_packet_asymmetry"]=(v("spkts")-v("dpkts"))/(v("spkts")+v("dpkts")+1)
        out["fe_total_bytes"]=np.log1p(v("sbytes")+v("dbytes"))
        out["fe_total_packets"]=np.log1p(v("spkts")+v("dpkts"))
        out["fe_loss_fraction"]=(v("sloss")+v("dloss"))/(v("spkts")+v("dpkts")+1)
        out["fe_ttl_gap"]=v("sttl")-v("dttl")
        out["fe_synack_fraction"]=v("synack")/(v("tcprtt")+1e-6)
        out["fe_window_asymmetry"]=(v("swin")-v("dwin"))/(v("swin")+v("dwin")+1)
        out["fe_jitter_asymmetry"]=(v("sjit")-v("djit"))/(v("sjit")+v("djit")+1)
        out["fe_interarrival_asymmetry"]=(v("sinpkt")-v("dinpkt"))/(v("sinpkt")+v("dinpkt")+1)
        out["fe_packet_length_gap"]=v("smean")-v("dmean")
        out["fe_load_asymmetry"]=(v("sload")-v("dload"))/(v("sload")+v("dload")+1)
        out["fe_context_locality"]=v("ct_dst_src_ltm")/(v("ct_src_ltm")+v("ct_dst_ltm")+1)
    return out


@dataclass
class ModelBundle:
    estimator: object
    preprocessor: object
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = False
    native_categorical: bool = False
    selected: list | None = None
    metadata: dict = field(default_factory=dict)

    def build_frame(self,frame):
        f=features(frame,self.raw_features,self.engineered)
        return f[self.selected] if self.selected else f

    def transform(self,frame):
        f=self.build_frame(frame)
        if self.native_categorical:
            numeric=[c for c in f if c not in CATEGORICAL]
            out=f.copy()
            out[numeric]=out[numeric].fillna(self.preprocessor)
            return out
        return self.preprocessor.transform(f).astype(np.float32)

    def predict_proba(self,frame):
        return np.asarray(self.estimator.predict_proba(self.transform(frame)),dtype=float)

    def feature_names(self):
        if self.native_categorical: return self.selected or list(features(pd.DataFrame({c:[0] for c in self.raw_features}),self.raw_features,self.engineered).columns)
        return [str(x).split("__",1)[-1] for x in self.preprocessor.get_feature_names_out()]


def make_preprocessor(frame,neural=False):
    cat=[c for c in frame if c in CATEGORICAL]; num=[c for c in frame if c not in CATEGORICAL]
    numerical=[("impute",SimpleImputer(strategy="median",keep_empty_features=True))]
    if neural: numerical.extend([("log",FunctionTransformer(log_numeric,feature_names_out="one-to-one")),("scale",StandardScaler())])
    encoder=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32) if neural else OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1,encoded_missing_value=-1)
    return ColumnTransformer([("num",Pipeline(numerical),num),("cat",encoder,cat)],verbose_feature_names_out=True)


def make_estimator(name,seed=42,overrides=None):
    params={}
    if name=="lightgbm":
        from lightgbm import LGBMClassifier
        cls=LGBMClassifier
        params=dict(n_estimators=650,learning_rate=.04,num_leaves=63,max_depth=-1,min_child_samples=20,
                    colsample_bytree=.85,subsample=.85,subsample_freq=1,reg_lambda=1.0,verbosity=-1,n_jobs=8,random_state=seed)
    elif name=="xgboost":
        from xgboost import XGBClassifier
        cls=XGBClassifier
        params=dict(n_estimators=650,learning_rate=.05,max_depth=7,min_child_weight=2,subsample=.85,colsample_bytree=.85,
                    reg_lambda=2.0,tree_method="hist",n_jobs=8,random_state=seed,eval_metric="mlogloss")
    elif name=="catboost":
        from catboost import CatBoostClassifier
        cls=CatBoostClassifier
        params=dict(iterations=900,learning_rate=.06,depth=7,loss_function="MultiClass",eval_metric="TotalF1:average=Macro",
                    thread_count=8,random_seed=seed,verbose=False,allow_writing_files=False,l2_leaf_reg=4)
    elif name in ["random_forest","extra_trees"]:
        from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
        cls=RandomForestClassifier if name=="random_forest" else ExtraTreesClassifier
        params=dict(n_estimators=300,max_features=.8,min_samples_leaf=1,n_jobs=8,random_state=seed)
    elif name=="logistic":
        from sklearn.linear_model import LogisticRegression
        cls=LogisticRegression; params=dict(C=1.0,max_iter=500,solver="lbfgs",random_state=seed)
    elif name=="mlp":
        from sklearn.neural_network import MLPClassifier
        cls=MLPClassifier
        params=dict(hidden_layer_sizes=(128,64),batch_size=1024,max_iter=100,early_stopping=True,
                    n_iter_no_change=12,validation_fraction=.1,learning_rate_init=.001,random_state=seed)
    else: raise ValueError(f"Unknown model: {name}")
    # Research metadata selects the validation stopping criterion, not an
    # estimator constructor option. Fixed full-data refits ignore this key.
    params.update({k:v for k,v in (overrides or {}).items() if k!='_early_stopping_metric'})
    return cls(**params)


@dataclass
class VotingBundle:
    models: list
    raw_features: list
    weights: list | None = None
    metadata: dict = field(default_factory=dict)
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = False

    def predict_proba(self,frame):
        weights=np.asarray(self.weights if self.weights is not None else np.ones(len(self.models)),dtype=float)
        weights=weights/weights.sum()
        return sum(w*m.predict_proba(frame) for w,m in zip(weights,self.models))


@dataclass
class AdjustedBundle:
    base: object
    bias: np.ndarray
    raw_features: list
    metadata: dict = field(default_factory=dict)
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = False

    def predict_proba(self,frame):
        p=np.asarray(self.base.predict_proba(frame))*np.exp(self.bias)
        return p/p.sum(axis=1,keepdims=True)


@dataclass
class StackingBundle:
    models: list
    meta: object
    raw_features: list
    metadata: dict = field(default_factory=dict)
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = False

    def predict_proba(self,frame):
        x=np.concatenate([m.predict_proba(frame) for m in self.models],axis=1)
        return np.asarray(self.meta.predict_proba(x))


@dataclass
class HierarchicalBundle:
    base: object
    gate: object
    attack: object
    mix: float
    raw_features: list
    metadata: dict = field(default_factory=dict)
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = False

    def predict_proba(self,frame):
        x=self.base.transform(frame)
        attack_probability=np.asarray(self.gate.predict_proba(x))[:,1]
        conditional=np.asarray(self.attack.predict_proba(x))
        probability=np.zeros((len(frame),len(self.classes)))
        normal=self.classes.index('Normal')
        indices=[i for i in range(len(self.classes)) if i!=normal]
        probability[:,normal]=1-attack_probability
        probability[:,indices]=attack_probability[:,None]*conditional
        return (1-self.mix)*self.base.predict_proba(frame)+self.mix*probability


@dataclass
class MinorityExpertBundle:
    base: object
    expert: object
    group_indices: list
    mix: float
    raw_features: list
    metadata: dict = field(default_factory=dict)
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = False

    def predict_proba(self,frame):
        probability=np.asarray(self.base.predict_proba(frame)).copy()
        group=np.asarray(self.group_indices)
        conditional=np.asarray(self.expert.predict_proba(self.base.transform(frame)))
        original=probability[:,group].copy()
        probability[:,group]=(1-self.mix)*original+self.mix*original.sum(axis=1,keepdims=True)*conditional
        return probability


@dataclass
class TemperatureBundle:
    base: object
    temperature: float
    raw_features: list
    metadata: dict = field(default_factory=dict)
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = False

    def predict_proba(self,frame):
        logit=np.log(np.clip(self.base.predict_proba(frame),1e-12,1))/self.temperature
        logit-=logit.max(axis=1,keepdims=True)
        probability=np.exp(logit)
        return probability/probability.sum(axis=1,keepdims=True)
