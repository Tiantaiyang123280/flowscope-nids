"""Exercise the running app through HTTP, including real CSV/Parquet inference."""
from pathlib import Path
import sys,io,time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import requests
import pandas as pd
from flowscope.io import write_json
from flowscope.paths import RESEARCH

base='http://127.0.0.1:8000'
checks=[]
def check(name,condition,detail=None):
    if not condition:raise AssertionError(name+': '+str(detail))
    checks.append({'name':name,'passed':True,'detail':detail})

runs=requests.get(base+'/api/runs',timeout=30).json()
run=next(r for r in runs if r['model']=='lightgbm' and r['status']=='complete')
frame=pd.read_csv(io.BytesIO(requests.get(base+'/api/datasets/sample',timeout=20).content),encoding='utf-8-sig').head(120)
for format in ['csv','parquet']:
    buf=io.BytesIO()
    if format=='csv':buf.write(frame.to_csv(index=False).encode('utf-8-sig'))
    else:frame.to_parquet(buf,index=False)
    r=requests.post(base+'/api/datasets',files={'file':('smoke.'+format,buf.getvalue())},timeout=30)
    check(format+' upload',r.status_code==200,r.text[:100] if r.status_code!=200 else None)
    data=r.json();check(format+' row count',data['metadata']['rows']==120)
    j=requests.post(base+'/api/predictions',json={'dataset_id':data['id'],'run_id':run['id']},timeout=10).json()['job_id']
    deadline=time.monotonic()+40
    while time.monotonic()<deadline:
        job=requests.get(base+'/api/jobs/'+j,timeout=10).json()
        if job['status'] in ['complete','failed']:break
        time.sleep(.25)
    check(format+' inference',job['status']=='complete',job.get('error'))
    result=requests.get(base+'/api/predictions/'+j+'?limit=20',timeout=20).json()
    check(format+' predictions',result['rows']==120 and len(result['samples'])==20)
    check(format+' aggregate',sum(result['class_counts'].values())==120)
    export=requests.get(base+'/api/predictions/'+j+'/export?format=csv',timeout=20)
    check(format+' export',len(pd.read_csv(io.BytesIO(export.content)))==120)
bad=requests.post(base+'/api/datasets',files={'file':('bad.csv',b'wrong,columns\n1,2\n')},timeout=10)
check('missing fields rejected',bad.status_code==422)
empty=requests.post(base+'/api/datasets',files={'file':('empty.csv',b'')},timeout=10)
check('empty upload rejected',empty.status_code==422)
unsupported=requests.post(base+'/api/datasets',files={'file':('bad.txt',b'test')},timeout=10)
check('unsupported format rejected',unsupported.status_code==422)
# Unknown categorical values are transformed using the fitted training mapping.
unknown=frame.head(10).copy();unknown['proto']='protocol_not_seen_in_training'
r=requests.post(base+'/api/datasets',files={'file':('unknown.csv',unknown.to_csv(index=False).encode())},timeout=10)
check('unknown category import',r.status_code==200)
j=requests.post(base+'/api/predictions',json={'dataset_id':r.json()['id'],'run_id':run['id']},timeout=10).json()['job_id']
deadline=time.monotonic()+30
while time.monotonic()<deadline:
    job=requests.get(base+'/api/jobs/'+j,timeout=10).json()
    if job['status'] in ['complete','failed']:break
    time.sleep(.25)
check('unknown category inference',job['status']=='complete',job.get('error'))
samples=requests.get(base+f"/api/runs/{run['id']}/samples?error_only=true&limit=3",timeout=20).json()['rows']
check('error samples filter',all(r['truth']!=r['prediction'] for r in samples))
explain=requests.get(base+f"/api/runs/{run['id']}/explain/{samples[0]['source_id']}",timeout=40)
check('SHAP explanation',explain.status_code==200,explain.text[:200] if explain.status_code!=200 else None)
check('SHAP attribution values',len(explain.json()['attributions'])>0)
write_json(RESEARCH/'validation_api.json',{'passed':True,'checks':checks,'scope':'Live HTTP API; CSV and Parquet uploads, real inference, unknown categories, rejection cases, export, error samples and SHAP.'})
print(json.dumps({'passed':len(checks),'checks':checks},ensure_ascii=False,indent=2))
