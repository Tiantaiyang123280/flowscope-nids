"""Self-contained raw42 inference packages, including causal context models."""
from dataclasses import dataclass,field
from pathlib import Path
import hashlib,json,re,threading,zipfile
import joblib
import numpy as np
from .data import CLASSES
from .io import read_json,write_json,sha256
from .paths import ROOT,ARTIFACTS,resolve_record_path
from .sequence_context import sequence_features
from .portable_unsw import PortableNonlinearBundle,CLI as POINTWISE_CLI

LOCK=threading.Lock()


@dataclass
class PortableCausalBundle:
    classifier:object
    standardizer:object
    models:list
    reference:object
    raw_features:list
    context:bool
    meta_weight:float
    metadata:dict=field(default_factory=dict)
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=False

    def predict_proba(self,frame):
        if not len(frame):return np.empty((0,10))
        p=np.stack([m.predict_proba(frame) for m in self.models],axis=1)
        logp=np.log(np.clip(p,1e-8,1)).reshape(len(frame),30).astype(np.float32)
        q=self.classifier.predict_proba(self.standardizer.transform(sequence_features(logp,self.context)))
        if self.meta_weight==1:return q
        return (1-self.meta_weight)*self.reference.predict_proba(frame)+self.meta_weight*q


CLI=POINTWISE_CLI.replace('writer=None;offset=0','writer=None;offset=0;carry=None;window=int(bundle.metadata.get("context_window",0))')
CLI=CLI.replace('p=bundle.predict_proba(frame);pred=p.argmax(axis=1)',
    'combined=pd.concat([carry,frame],ignore_index=True) if window and carry is not None else frame\n'
    '            prefix=len(carry) if window and carry is not None else 0\n'
    '            p=bundle.predict_proba(combined)[prefix:]\n'
    '            if window:carry=combined.tail(window).copy()\n'
    '            pred=p.argmax(axis=1)')
CLI=CLI.replace('import flowscope.portable_unsw','import flowscope.portable_ordered').replace('Path(flowscope.portable_unsw.__file__)','Path(flowscope.portable_ordered.__file__)')


def inline_model(model,dependencies,cache=None):
    # Builder-only imports do not become standalone inference dependencies.
    from .sequence_context import CausalSequenceBundle
    from .sequence_confirmation import CausalSeedMeanBundle
    from .nonlinear_stack_focus import NonlinearStackBundle
    from .modeling import ModelBundle,VotingBundle,AdjustedBundle,HierarchicalBundle
    if cache is None:cache={}
    def load(path,digest):
        resolved=resolve_record_path(path)
        if sha256(resolved)!=digest:raise ValueError('推理组件校验值发生变化')
        dependencies[str(resolved)]=digest
        if digest not in cache:cache[digest]=inline_model(joblib.load(resolved),dependencies,cache)
        return cache[digest]
    if isinstance(model,CausalSeedMeanBundle):
        members=[load(path,digest) for path,digest in zip(model.member_paths,model.member_sha256)]
        window=max(int(m.metadata.get('context_window',0)) for m in members)
        return VotingBundle(members,model.raw_features,metadata={**model.metadata,'context_window':window,'requires_ordered_batch':bool(window)},engineered=False)
    if isinstance(model,CausalSequenceBundle):
        members=[load(path,digest) for path,digest in zip(model.source_paths,model.source_sha256)]
        reference=load(model.reference_path,model.reference_sha256)
        metadata={**model.metadata,'context_window':16 if model.context else 0,'requires_ordered_batch':bool(model.context)}
        return PortableCausalBundle(model.classifier,model.standardizer,members,reference,model.raw_features,model.context,model.meta_weight,metadata)
    if isinstance(model,NonlinearStackBundle):
        members=[load(path,digest) for path,digest in zip(model.source_paths,model.source_sha256)]
        reference=load(model.reference_path,model.reference_sha256)
        return PortableNonlinearBundle(model.estimator,model.representation,members,model.raw_preprocessor,model.raw_selected,reference,model.mix,model.raw_features,metadata=model.metadata)
    if isinstance(model,VotingBundle):return VotingBundle([inline_model(m,dependencies,cache) for m in model.models],model.raw_features,model.weights,model.metadata,engineered=model.engineered)
    if isinstance(model,AdjustedBundle):return AdjustedBundle(inline_model(model.base,dependencies,cache),model.bias,model.raw_features,model.metadata,engineered=model.engineered)
    if isinstance(model,(ModelBundle,HierarchicalBundle)):return model
    raise ValueError('该模型尚无通过验证的独立推理打包适配器')


def package(run_id):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',run_id):raise ValueError('模型编号无效')
    record=read_json(ARTIFACTS/'runs'/run_id/'run.json')
    if not record or record.get('status')!='complete':raise ValueError('模型尚未完成')
    source=resolve_record_path(record['model_path'])
    if not source.resolve().is_relative_to((ARTIFACTS/'models').resolve()) or sha256(source)!=record['model_sha256']:raise ValueError('模型文件校验失败')
    with LOCK:
        dependencies={};model=inline_model(joblib.load(source),dependencies)
        required=['__init__.py','portable_ordered.py','portable_unsw.py','sequence_context.py','modeling.py','data.py','io.py','paths.py']
        files=[ROOT/'flowscope'/n for n in required]
        fingerprint=hashlib.sha256(json.dumps(dict(model_sha256=record['model_sha256'],dependencies=dependencies,
            sources={p.name:sha256(p) for p in files},requirements=sha256(ROOT/'requirements.lock.txt')),sort_keys=True).encode()).hexdigest()
        folder=ARTIFACTS/'deployments/complete'/run_id/fingerprint[:16];archive=folder/(run_id+'-complete.zip');saved=read_json(folder/'package.json')
        if saved and archive.exists() and sha256(archive)==saved['archive_sha256']:return archive
        folder.mkdir(parents=True,exist_ok=True);weights=folder/'model.joblib';joblib.dump(model,weights,compress=3)
        window=int(model.metadata.get('context_window',0));contract=dict(format_version=2,run_id=run_id,evaluation=record['evaluation'],raw_features=model.raw_features,
            classes=model.classes,row_independent=not bool(window),context_window=window,sequence_policy='Keepinputfileorder;emptycontextatstart;carrypreceding16rowsacrosschunks' if window else 'Independentrows',
            model_dependencies_embedded=True,model_sha256=sha256(weights),original_model_sha256=record['model_sha256'],original_metric_macro_f1=record['metrics']['macro_f1'])
        write_json(folder/'contract.json',contract);(folder/'predict.py').write_text(CLI,encoding='utf-8')
        (folder/'README.txt').write_text('FlowScope完整推理包\n包含模型权重、预处理器、全部嵌套组件、字段和类别映射、锁定依赖与推理源码。\n'
            '安装锁定依赖后运行：python predict.py --input 流量.parquet --output 结果.parquet\n'
            'CSV/Parquet均可；保留输入记录顺序，分块自动衔接上下文。42项字段与评估范围见contract.json。\n'
            '输入不需要标签。记录顺序不等同于采集时间。\n',encoding='utf-8')
        entries=[(weights,'model.joblib'),(folder/'contract.json','contract.json'),(folder/'predict.py','predict.py'),(folder/'README.txt','README.txt'),(ROOT/'requirements.lock.txt','requirements.lock.txt')]
        entries.extend((p,p.relative_to(ROOT).as_posix()) for p in files);manifest={name:sha256(p) for p,name in entries}
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for path,name in entries:z.write(path,name,compress_type=zipfile.ZIP_STORED if name=='model.joblib' else zipfile.ZIP_DEFLATED)
            z.writestr('source_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            for name,digest in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
        write_json(folder/'package.json',dict(run_id=run_id,fingerprint=fingerprint,archive=str(archive),archive_sha256=sha256(archive),model_sha256=sha256(weights),dependencies=dependencies,contract=contract))
        return archive
