"""Self-contained package for conflict-aware UNSW development candidates."""
from dataclasses import dataclass,field
from pathlib import Path
import hashlib
import json
import re
import threading
import zipfile

import joblib
import numpy as np

from .data import CLASSES
from .io import read_json,write_json,sha256
from .modeling import load_bundle
from .paths import ROOT,ARTIFACTS,resolve_record_path

LOCK=threading.Lock()


@dataclass
class PortableAmbiguityBundle:
    base:object
    expert:object
    conflicts:object
    group:list
    fallback:bool
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def predict_proba(self,frame):
        p=self.base.predict_proba(frame);q=self.expert.predict_proba(frame)
        use=~self.conflicts.query(frame,2,0)[1] if self.fallback else np.ones(len(frame),dtype=bool)
        original=p[:,self.group].copy();mass=original.sum(axis=1,keepdims=True)
        updated=(1-self.mix)*original+self.mix*mass*q
        p[np.ix_(use,self.group)]=updated[use]
        return p


@dataclass
class PortableNonlinearBundle:
    estimator:object
    representation:str
    models:list
    raw_preprocessor:object
    raw_selected:object
    reference:object
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def predict_proba(self,frame):
        from .modeling import features
        raw=None;scores=None
        if self.representation!='scores':
            built=features(frame,self.raw_features,self.engineered)
            if self.raw_selected:built=built[self.raw_selected]
            raw=self.raw_preprocessor.transform(built).astype(np.float32)
        if self.representation!='raw':
            p=np.stack([m.predict_proba(frame) for m in self.models],axis=1)
            scores=np.log(np.clip(p,1e-8,1)).reshape(len(frame),-1).astype(np.float32)
        x=raw if self.representation=='raw' else scores if self.representation=='scores' else np.column_stack([raw,scores]).astype(np.float32)
        return (1-self.mix)*self.reference.predict_proba(frame)+self.mix*self.estimator.predict_proba(x)


CLI=r'''"""Portable raw42-field inference. No project artifact paths are needed."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joblib,numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from flowscope.data import CATEGORICAL

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--batch-size',type=int,default=5000)
    args=parser.parse_args()
    source,destination=Path(args.input),Path(args.output)
    if not 1<=args.batch_size<=100000:raise ValueError('batch-size must be1..100000')
    if destination.exists():raise ValueError('Output already exists; choose a new output path')
    if source.suffix.lower() not in ['.csv','.parquet'] or destination.suffix.lower() not in ['.csv','.parquet']:
        raise ValueError('Input/output must be CSV or Parquet')
    bundle=joblib.load(Path(__file__).with_name('model.joblib'))
    if source.suffix.lower()=='.csv':
        batches=(pa.Table.from_pandas(f,preserve_index=False) for f in pd.read_csv(source,chunksize=args.batch_size,dtype='string'))
    else:
        batches=(pa.Table.from_batches([b]) for b in pq.ParquetFile(source).iter_batches(batch_size=args.batch_size))
    writer=None;offset=0
    reserved={'row_index','prediction','predicted_class','confidence'}|{'p_'+c for c in bundle.classes}
    try:
        for table in batches:
            missing=[c for c in bundle.raw_features if c not in table.column_names]
            if missing:raise ValueError('Missing required fields: '+', '.join(missing))
            frame=table.to_pandas()
            for c in CATEGORICAL:frame[c]=frame[c].astype('string')
            p=bundle.predict_proba(frame);pred=p.argmax(axis=1)
            names=[];taken=set(table.column_names)|reserved
            for name in table.column_names:
                if name in reserved:
                    renamed='input_'+name
                    while renamed in taken:renamed='input_'+renamed
                    taken.add(renamed);names.append(renamed)
                else:names.append(name)
            out=table.rename_columns(names).replace_schema_metadata(None)
            out=out.append_column('row_index',pa.array(np.arange(offset+1,offset+len(frame)+1,dtype=np.int64)))
            out=out.append_column('prediction',pa.array(pred.astype(np.int64)))
            out=out.append_column('predicted_class',pa.array(np.asarray(bundle.classes)[pred]))
            out=out.append_column('confidence',pa.array(p.max(axis=1)))
            for c,name in enumerate(bundle.classes):out=out.append_column('p_'+name,pa.array(p[:,c]))
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.suffix.lower()=='.parquet':
                if writer is None:writer=pq.ParquetWriter(destination,out.schema,compression='zstd')
                writer.write_table(out)
            else:out.to_pandas().to_csv(destination,index=False,encoding='utf-8-sig',mode='w' if offset==0 else 'a',header=offset==0)
            offset+=len(frame)
    finally:
        if writer is not None:writer.close()
    if not offset:raise ValueError('Input has no rows')
    import flowscope.portable_unsw
    modules={name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items()
        if (name=='flowscope' or name.startswith('flowscope.')) and getattr(module,'__file__',None)}
    print(json.dumps({'rows':offset,'model_module':str(Path(flowscope.portable_unsw.__file__).resolve()),
        'module_files':modules,'output':str(destination.resolve())},ensure_ascii=False))

if __name__=='__main__':main()
'''


def package(run_id):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',run_id):raise ValueError('Invalid run identifier')
    record=read_json(ARTIFACTS/'runs'/run_id/'run.json')
    if not record or record.get('status')!='complete':raise ValueError('A complete development candidate is required')
    if sha256(resolve_record_path(record['model_path']))!=record['model_sha256']:raise ValueError('Candidate model hash changed')
    model=load_bundle(record['model_path'])
    from .ambiguity_focus import AmbiguityFocusBundle
    from .nonlinear_stack_focus import NonlinearStackBundle
    from .modeling import ModelBundle,VotingBundle
    def dependency_state(item,prefix=''):
        if isinstance(item,AmbiguityFocusBundle):
            actual={prefix+name:sha256(resolve_record_path(getattr(item,name))) for name in ['base_path','expert_path','conflicts_path']}
            expected=dict(zip([prefix+n for n in ['base_path','expert_path','conflicts_path']],[item.base_sha256,item.expert_sha256,item.conflicts_sha256]))
        elif isinstance(item,NonlinearStackBundle):
            actual={prefix+'reference':sha256(resolve_record_path(item.reference_path)),**{prefix+'source'+str(i):sha256(resolve_record_path(p)) for i,p in enumerate(item.source_paths)}}
            expected={prefix+'reference':item.reference_sha256,**{prefix+'source'+str(i):v for i,v in enumerate(item.source_sha256)}}
        elif isinstance(item,VotingBundle):
            actual={}
            for i,child in enumerate(item.models):actual.update(dependency_state(child,prefix+str(i)+'/'))
            return actual
        elif isinstance(item,ModelBundle):return {}
        else:raise ValueError('The selected composite needs a verified portable adapter')
        if actual!=expected:raise ValueError('Candidate dependency hash changed')
        return actual
    dependencies=dependency_state(model)
    required_modules=['__init__.py','portable_unsw.py','data.py','io.py','modeling.py','paths.py',
        'ambiguity_focus.py','confusion_focus.py','metrics.py','signature_posterior.py']
    sources=[ROOT/'flowscope'/name for name in required_modules]
    if not all(p.is_file() for p in sources):raise ValueError('A required inference source module is missing')
    fingerprint=hashlib.sha256(json.dumps({'run':record['model_sha256'],'dependencies':dependencies,
        'sources':{str(p.relative_to(ROOT)):sha256(p) for p in sources},'requirements':sha256(ROOT/'requirements.lock.txt')},sort_keys=True).encode()).hexdigest()
    folder=ARTIFACTS/'deployments/unsw'/run_id/fingerprint[:16]
    archive=folder/(run_id+'-portable.zip');receipt=folder/'package.json'
    with LOCK:
        saved=read_json(receipt)
        if archive.exists() and saved and saved['fingerprint']==fingerprint and sha256(archive)==saved['archive_sha256']:
            return archive
        folder.mkdir(parents=True,exist_ok=True)
        def convert(item):
            metadata={**item.metadata,'original_run_id':run_id,'evaluation':record['evaluation']}
            if isinstance(item,AmbiguityFocusBundle):
                return PortableAmbiguityBundle(load_bundle(item.base_path),joblib.load(resolve_record_path(item.expert_path)),
                    joblib.load(resolve_record_path(item.conflicts_path)),[CLASSES.index(c) for c in ['Analysis','Backdoor','DoS','Exploits']],
                    item.fallback,item.mix,item.raw_features,metadata=metadata)
            if isinstance(item,VotingBundle):return VotingBundle([convert(child) for child in item.models],item.raw_features,item.weights,metadata,engineered=item.engineered)
            if isinstance(item,ModelBundle):return item
            children=[load_bundle(p) for p in item.source_paths];reference=load_bundle(item.reference_path)
            if not all(isinstance(m,ModelBundle) for m in children+[reference]):raise ValueError('Portable nonlinear dependencies must be inline tabular model bundles')
            return PortableNonlinearBundle(item.estimator,item.representation,children,item.raw_preprocessor,item.raw_selected,
                reference,item.mix,item.raw_features,metadata=metadata)
        portable=convert(model)
        weights=folder/'model.joblib';joblib.dump(portable,weights,compress=3)
        contract={'format_version':1,'run_id':run_id,'evaluation':record['evaluation'],'raw_features':model.raw_features,
            'classes':CLASSES,'engineered_features':13,'row_independent':True,
            'score_semantics':'Normalized class decision scores from the validated composite classifier',
            'model_sha256':sha256(weights),'original_recipe_model_sha256':record['model_sha256'],
            'model_dependencies_embedded':True,'development_macro_f1':record['metrics']['macro_f1']}
        write_json(folder/'contract.json',contract)
        (folder/'predict.py').write_text(CLI,encoding='utf-8')
        (folder/'README.txt').write_text('UNSW十分类开发候选完整模型包\n\n包含权重、预处理器、全部推理组件、42项输入字段、10类映射及推理源码。\n'
            '使用原锁定Python依赖，解压后运行：\npython predict.py --input input.parquet --output predictions.parquet\n'
            'CSV与Parquet均支持；大文件分批推理，原始字段与重复ID保留。输入不需要标签。\n'
            '这是开发验证候选。官方测试结果在项目的冻结评估记录中另列。\n',encoding='utf-8')
        entries=[(weights,'model.joblib'),(folder/'contract.json','contract.json'),(folder/'predict.py','predict.py'),
            (folder/'README.txt','README.txt'),(ROOT/'requirements.lock.txt','requirements.lock.txt')]
        entries.extend((p,p.relative_to(ROOT).as_posix()) for p in sources)
        manifest={name:sha256(p) for p,name in entries}
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for p,name in entries:z.write(p,name)
            z.writestr('source_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            for name,digest in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
        write_json(receipt,{'fingerprint':fingerprint,'archive_sha256':sha256(archive),'archive':str(archive),
            'model_sha256':sha256(weights),'embedded_dependencies':dependencies,'source_files':len(sources),'run_id':run_id})
    return archive
