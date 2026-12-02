"""Package frozen graph weights with their exact numerical inference source."""
from pathlib import Path
import inspect,json,zipfile,hashlib
from .nf_graph_detection import detector,normalize,IPS,MAX_ROWS
from .nf_platform import BENCH
from .nf_detection import verified
from .paths import ROOT,RESEARCH
from .io import read_json,write_json,sha256


def package(id):
    info=detector(id);freeze_file=RESEARCH/'freezes/nf-v2-direction-20261102.json';declaration=read_json(freeze_file)
    assert sha256(freeze_file)==info['freeze_sha256'];snapshot=RESEARCH/'code_snapshots/nf-v2-direction-20261102';folder=BENCH/'graph_deploy_packages'/id;folder.mkdir(parents=True,exist_ok=True)
    archive=folder/'model-package.zip';receipt=read_json(folder/'package.json');generator_sha256=sha256(Path(__file__));normalizer_source_sha256=hashlib.sha256(inspect.getsource(normalize).encode('utf-8')).hexdigest()
    if archive.exists() and receipt and receipt.get('generator_sha256')==generator_sha256 and receipt.get('normalizer_source_sha256')==normalizer_source_sha256 and receipt['source_model_sha256']==info['model_sha256']:verified(archive,receipt['archive_sha256']);return archive
    sources=['flowscope/nf_direction_challenge.py','flowscope/nf_extension.py','flowscope/paths.py','flowscope/io.py','requirements.lock.txt']
    for name in sources:assert sha256(snapshot/name)==declaration['source_sha256'][name]
    contract={'schema_version':1,'model_id':id,'source_model_sha256':info['model_sha256'],'freeze_sha256':info['freeze_sha256'],'seed':info['seed'],
              'required_field_order':info['required_fields'],'field_types':{k:'string' if k in IPS else 'float64' for k in info['required_fields']},'requires_whole_graph':True,'max_upload_rows':MAX_ROWS,
              'detector_class_mapping':{'0':'Benign','1':'Attack'},'auxiliary_estimator_target_mapping':{'0':'Observed normal training pair','1':'Synthetic absent normal-node pair'},
              'score_is_attack_probability':False,'threshold':info['threshold'],'prediction_rule':'float32 score > frozen validation threshold',
              'preprocessing':'Missing IP→0 string; strict numeric parse; missing/nonfinite numeric→0; frozen normal-training MinMax; clip[-10,10]; whole-file incoming/outgoing numeric means and source/destination concatenation',
              'identity_lookup':False,'scope':'The entire input file defines one graph. Scores change if graph context changes; small examples do not reproduce original benchmark context.',
              'source_files_sha256':{name:declaration['source_sha256'][name] for name in sources},'data_license':'Permitted Re-Use with Commercial Use Restriction'}
    code='import sys\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nimport joblib\nIPS='+repr(IPS)+'\n\n'+inspect.getsource(normalize)
    code+='''
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: python predict.py input.csv_or_parquet output.csv')
    model=joblib.load(Path(__file__).with_name('model.joblib'))
    source=Path(sys.argv[1]);frame=pd.read_parquet(source) if source.suffix.lower()=='.parquet' else pd.read_csv(source,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    if not 1<=len(frame)<=1000000:raise ValueError('Expected one complete graph,1..1000000rows')
    score=model.anomaly_score(normalize(frame,IPS+model.numeric_features));prediction=(score>model.threshold).astype(int)
    reserved={'row_number','prediction','predicted_class','anomaly_score','threshold'};used=set(reserved);aliases={}
    for column in frame.columns:
        name=column
        while name in used:name='input_'+name
        aliases[column]=name;used.add(name)
    output=frame.rename(columns=aliases);output['row_number']=np.arange(1,len(frame)+1);output['prediction']=prediction
    output['predicted_class']=np.where(prediction==1,'Attack','Benign');output['anomaly_score']=score;output['threshold']=model.threshold
    output.to_csv(sys.argv[2],index=False,encoding='utf-8-sig')
'''
    temporary=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('contract.json',json.dumps(contract,ensure_ascii=False,indent=2));z.writestr('predict.py',code);z.writestr('flowscope/__init__.py','')
        z.writestr('README.txt','冻结双向图ExtraTrees模型及完整预处理。使用已锁定项目虚拟环境：python predict.py input.csv output.csv\n整个文件是一张图，不能独立分块后拼接为同一结果。分数来自正常边与合成非边辅助分类器，不是攻击概率。contract.json记录51字段、类别、阈值与局限。模型来源仅为本项目已冻结权重。\n')
        z.write(info['model_path'],'model.joblib')
        for name in sources:z.write(snapshot/name,name)
    with zipfile.ZipFile(temporary) as z:assert z.testzip() is None and z.read('model.joblib')==Path(info['model_path']).read_bytes()
    temporary.replace(archive);write_json(folder/'package.json',{'model_id':id,'source_model_sha256':info['model_sha256'],'archive_sha256':sha256(archive),'generator_sha256':generator_sha256,'normalizer_source_sha256':normalizer_source_sha256,'archive_bytes':archive.stat().st_size,'new_model_fit':False});return archive
