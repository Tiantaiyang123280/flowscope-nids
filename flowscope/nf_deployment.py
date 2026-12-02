"""Portable JSON statistical model packages, checked against frozen weights."""
from pathlib import Path
import inspect,json,zipfile,io
import numpy as np,pandas as pd
from .nf_detection import detector,normalize,REQUIRED,verified,_model
from .nf_service_density import feature_keys
from .nf_density import pair_keys
from .nf_platform import BENCH
from .paths import ROOT,RESEARCH
from .io import read_json,write_json,sha256,json_safe


def portable_score(state,frame):
    frame=normalize(frame)
    pair=pair_keys(frame).map(state['pair_counts']).fillna(0).to_numpy(dtype=float)
    joint=feature_keys(frame,state['feature_names']).map(state['feature_counts']).fillna(0).to_numpy(dtype=float)
    z=state['normal_rows']+len(state['feature_counts'])+1
    return np.asarray((pair==0).astype(float)+state['joint_weight']*(-np.log((joint+1)/z)/np.log(z)),dtype=np.float32)


def package(id):
    info=detector(id);model=_model(info['model_path'],info['model_sha256'])
    folder=BENCH/'deploy_packages'/id;folder.mkdir(parents=True,exist_ok=True);archive=folder/'model-package.zip';receipt=read_json(folder/'package.json')
    generator_sources={n:sha256(Path(__file__).with_name(n)) for n in ['nf_deployment.py','nf_detection.py','nf_service_density.py','nf_density.py']}
    if archive.exists() and receipt and receipt['source_model_sha256']==info['model_sha256'] and receipt.get('generator_sources')==generator_sources:
        verified(archive,receipt['archive_sha256']);return archive
    state=json_safe({'schema_version':1,'family':'normal_service_density','pair_counts':model.pair_counts,'feature_counts':model.feature_counts,
                     'feature_names':model.feature_names,'normal_rows':model.normal_rows,'joint_weight':.05,'threshold':model.threshold})
    contract={'schema_version':1,'dataset':'NF-UNSW-NB15-v3','model_id':id,'seed':info['seed'],'source_model_sha256':info['model_sha256'],
              'freeze_sha256':info['freeze_sha256'],'required_field_order':REQUIRED,'field_types':{k:'string' if k in REQUIRED[:2] else 'float64' for k in REQUIRED},
              'class_mapping':{'0':'Benign','1':'Attack'},'prediction_rule':'score > threshold','threshold':model.threshold,
              'preprocessing':'IPs missing/empty→0 string; numeric nonfinite/missing→0; strict numeric parse; service keys float64 string normalization',
              'score_is_probability':False,'scope':'Stable training-network normal IP-pair support and protocol/service/TTL statistics; independent network renaming is not supported.',
              'dataset_source':'https://staff.itee.uq.edu.au/marius/NIDS_datasets/','dataset_license':'Permitted Re-Use with Commercial Use Restriction',
              'source_of_reported_test_metrics':'Immutable nf-v1-20261101 cohort; packaging does not fit or select any model'}
    header='import json,sys\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nREQUIRED='+repr(REQUIRED)+'\nIPS=REQUIRED[:2]\n\n'
    code=header+'\n\n'.join(inspect.getsource(f) for f in [normalize,feature_keys,pair_keys,portable_score])
    code+='''

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: python predict.py input.csv output.csv')
    state=json.loads(Path(__file__).with_name('state.json').read_text(encoding='utf-8'))
    frame=pd.read_csv(sys.argv[1],dtype=str,keep_default_na=False,encoding='utf-8-sig')
    score=portable_score(state,frame);prediction=(score>state['threshold']).astype(int)
    reserved={'row_number','prediction','predicted_class','anomaly_score'};aliases={};used=set(reserved)
    for column in frame.columns:
        name=column
        while name in used:name='input_'+name
        aliases[column]=name;used.add(name)
    output=frame.rename(columns=aliases);output['row_number']=np.arange(1,len(frame)+1)
    output['prediction']=prediction;output['predicted_class']=np.where(prediction==1,'Attack','Benign');output['anomaly_score']=score
    output.to_csv(sys.argv[2],index=False,encoding='utf-8-sig')
'''
    with zipfile.ZipFile(archive.with_suffix('.zip.partial'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('state.json',json.dumps(state,ensure_ascii=False,indent=2));z.writestr('contract.json',json.dumps(contract,ensure_ascii=False,indent=2));z.writestr('predict.py',code)
        z.writestr('README.txt','统计检测模型包。predict.py只需numpy和pandas，不需加载pickle或完整项目。\n在项目虚拟环境中执行：python predict.py input.csv output.csv\nstate.json保留全部训练统计参数，contract.json说明字段顺序、类别和局限。分数不是攻击概率。\n原始冻结模型保留为original-model.joblib，需项目flowscope代码才能直接加载。\n')
        z.write(info['model_path'],'original-model.joblib');z.write(ROOT/'requirements.lock.txt','project-requirements.lock.txt')
    temporary=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None
        assert z.read('original-model.joblib')==Path(info['model_path']).read_bytes()
    temporary.replace(archive)
    write_json(folder/'package.json',{'model_id':id,'source_model_sha256':info['model_sha256'],'archive_sha256':sha256(archive),'archive_bytes':archive.stat().st_size,'archive':str(archive),'source_freeze_sha256':info['freeze_sha256'],'new_model_fit':False,'generator_sources':generator_sources})
    return archive
