"""Install a hash-pinned official sampler into an optional, project-local directory."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,subprocess,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import requests
from flowscope.paths import ROOT,RESEARCH
from flowscope.io import read_json,write_json,sha256

VERSION='0.14.2'
WHEEL_SHA='f9b81c47231aa1e3a71a1e4b3cc85b42e3b14f85e3a36922f3323c4da23605ef'
URL='https://files.pythonhosted.org/packages/91/54/760ccac7d8feeea0c191767a6b025d3ca5014084443ff48afb6fb24ef056/imbalanced_learn-0.14.2-py3-none-any.whl'
COMPAT_SHA='b555db6c09d21eb50ee4a767dc08478a865f33f0e42b3ff8fc33f33c616bd7c1'
COMPAT_URL='https://files.pythonhosted.org/packages/b0/20/47a7e947757008be1b77f1c6a6861d26a84ef4b4ea3e6ebf4eff24f24d5d/sklearn_compat-0.1.6-py3-none-any.whl'


def main():
    original_lock_sha=sha256(ROOT/'requirements.lock.txt')
    destination=ROOT/'tools/optional/resampling';destination.mkdir(parents=True,exist_ok=True)
    wheel=ROOT/'tools/wheels/imbalanced_learn-0.14.2-py3-none-any.whl'
    wheel.parent.mkdir(parents=True, exist_ok=True)
    if not wheel.exists():
        response=requests.get(URL,timeout=30);response.raise_for_status();assert hashlib.sha256(response.content).hexdigest()==WHEEL_SHA
        wheel.write_bytes(response.content)
    assert sha256(wheel)==WHEEL_SHA
    if not (destination/'imblearn/__init__.py').exists():
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(destination),str(wheel)],check=True)
    compat_wheel=ROOT/'tools/wheels/sklearn_compat-0.1.6-py3-none-any.whl'
    if not compat_wheel.exists():
        response=requests.get(COMPAT_URL,timeout=30);response.raise_for_status();assert hashlib.sha256(response.content).hexdigest()==COMPAT_SHA
        compat_wheel.write_bytes(response.content)
    assert sha256(compat_wheel)==COMPAT_SHA
    if not (destination/'sklearn_compat/__init__.py').exists():
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(destination),str(compat_wheel)],check=True)
    sys.path.insert(0,str(destination))
    import imblearn,numpy,sklearn
    from imblearn.over_sampling import BorderlineSMOTE,RandomOverSampler
    import numpy as np
    assert imblearn.__version__==VERSION
    # Smoke check actual imports and a real small training-only interpolation.
    rng=np.random.default_rng(42);x=rng.normal(size=(80,4));y=np.r_[np.zeros(60,dtype=int),np.ones(20,dtype=int)]
    a,b=BorderlineSMOTE(sampling_strategy={1:30},random_state=42).fit_resample(x,y)
    assert len(a)==len(b)==90 and np.bincount(b).tolist()==[60,30]
    assert sha256(ROOT/'requirements.lock.txt')==original_lock_sha
    receipt_path=RESEARCH/'resampling_optional_environment_validation.json'
    receipt={
        'passed':True,'package':'imbalanced-learn','version':VERSION,'wheel_url':URL,'wheel_sha256':WHEEL_SHA,
        'installation_directory':str(destination),'numpy':numpy.__version__,'sklearn':sklearn.__version__,
        'sklearn_compat_version':'0.1.6','sklearn_compat_wheel_sha256':COMPAT_SHA,
        'main_requirements_sha256_unchanged':original_lock_sha,'main_environment_dependencies_not_modified':True,
        'actual_sampler_import_and_80row_smoke_passed':True,'benchmark_model_fits':0,'new_test_evaluations':0,
        'source_sha256':sha256(Path(__file__)),'checked_at':datetime.now(timezone.utc).isoformat()}
    old=read_json(receipt_path,{})
    if old:
        semantic=lambda r:{k:v for k,v in r.items() if k not in ['source_sha256','checked_at']}
        if semantic(old)!=semantic(receipt):raise RuntimeError('The optional environment changed; preserve the old scientific receipt and register a separate study.')
        write_json(RESEARCH/'resampling_optional_environment_recheck_validation.json',{
            'passed':True,'original_receipt_sha256_retained':sha256(receipt_path),'source_sha256':sha256(Path(__file__)),
            'actual_import_and_sampler_smoke_repeated':True,'checked_at':receipt['checked_at']})
    else:write_json(receipt_path,receipt)
    print('Optionalimbalanced-learn0.14.2 verified;coreenvironment unchanged;real sampler smoke passed.')


if __name__=='__main__':main()
