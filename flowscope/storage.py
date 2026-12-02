import json
import sqlite3
import os
import psutil
from contextlib import contextmanager
from datetime import datetime,timezone
from .paths import RUNTIME,ARTIFACTS,ensure_dirs
from .io import read_json,json_safe


def now(): return datetime.now(timezone.utc).isoformat()


@contextmanager
def connection():
    ensure_dirs()
    db=sqlite3.connect(RUNTIME/"flowscope.sqlite",timeout=30)
    db.row_factory=sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    try:
        yield db
        db.commit()
    finally: db.close()


def initialize():
    with connection() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, name TEXT, path TEXT, created_at TEXT, metadata TEXT);
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT, status TEXT, created_at TEXT, updated_at TEXT, payload TEXT, result TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS experiment_index(id TEXT PRIMARY KEY, file_path TEXT, mtime_ns INTEGER, metadata TEXT);
        """)
        db.execute('BEGIN IMMEDIATE')
        columns={r['name'] for r in db.execute('PRAGMA table_info(jobs)')}
        for column,kind in [('owner_pid','INTEGER'),('owner_created','REAL')]:
            if column not in columns:db.execute(f'ALTER TABLE jobs ADD COLUMN {column} {kind}')


def put_dataset(id,name,path,metadata):
    with connection() as db:
        db.execute("INSERT OR REPLACE INTO datasets VALUES(?,?,?,?,?)",(id,name,str(path),now(),json.dumps(metadata,ensure_ascii=False)))


def datasets():
    with connection() as db:
        return [{**dict(row),"metadata":json.loads(row["metadata"])} for row in db.execute("SELECT * FROM datasets ORDER BY created_at DESC")]


def dataset(id): return next((x for x in datasets() if x["id"]==id),None)


def create_job(id,kind,payload):
    with connection() as db:
        db.execute("INSERT INTO jobs (id,kind,status,created_at,updated_at,payload,result,error,owner_pid,owner_created) VALUES(?,?,?,?,?,?,?,?,?,?)",(id,kind,"queued",now(),now(),json.dumps(payload,ensure_ascii=False),None,None,os.getpid(),psutil.Process().create_time()))


def update_job(id,status,result=None,error=None):
    with connection() as db:
        db.execute("UPDATE jobs SET status=?,updated_at=?,result=?,error=? WHERE id=?",(status,now(),json.dumps(json_safe(result),ensure_ascii=False,allow_nan=False) if result is not None else None,error,id))


def _process_alive(pid,created=None,training_id=None):
    if not pid:return False
    try:
        p=psutil.Process(pid)
        if not p.is_running() or p.status()==psutil.STATUS_ZOMBIE:return False
        if created is not None and abs(p.create_time()-created)>.001:return False
        if training_id is not None:
            command=p.cmdline()
            if 'flowscope.experiments' not in command or '--run-id' not in command:return False
            return command[command.index('--run-id')+1]==training_id
        return True
    except psutil.NoSuchProcess:return False
    except psutil.AccessDenied:return True


def _reconcile_rows(rows):
    for row in rows:
        if row['status'] not in ['queued','running']:continue
        if row['kind']=='train':
            record=read_json(ARTIFACTS/'runs'/row['id']/'run.json',{})
            if record.get('status')=='complete':
                update_job(row['id'],'complete',{'run_id':row['id']});continue
            if record.get('status')=='failed':
                update_job(row['id'],'failed',error=record.get('error','训练失败'));continue
            if record.get('status')=='running' and _process_alive(record.get('pid'),training_id=row['id']):continue
        if not _process_alive(row.get('owner_pid'),row.get('owner_created')):
            update_job(row['id'],'failed',error='任务所属服务进程已中断。原始输入与已保存结果保留，可重新运行。')


def _decode_job(row):
    return {**dict(row),'payload':json.loads(row['payload']),'result':json_safe(json.loads(row['result'])) if row['result'] else None}


def jobs(limit=100,offset=0):
    with connection() as db:
        active=[dict(r) for r in db.execute("SELECT * FROM jobs WHERE status IN ('running','queued')")]
    _reconcile_rows(active)
    with connection() as db:
        return [_decode_job(r) for r in db.execute('SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?',(min(max(int(limit),1),500),max(int(offset),0)))]


def job(id):
    with connection() as db:row=db.execute('SELECT * FROM jobs WHERE id=?',(id,)).fetchone()
    if not row:return None
    _reconcile_rows([dict(row)])
    with connection() as db:return _decode_job(db.execute('SELECT * FROM jobs WHERE id=?',(id,)).fetchone())


def recover_jobs():
    with connection() as db:
        active=[dict(r) for r in db.execute("SELECT * FROM jobs WHERE status IN ('running','queued')")]
    _reconcile_rows(active)


def indexed_runs():
    with connection() as db:
        db.execute('CREATE TABLE IF NOT EXISTS experiment_index(id TEXT PRIMARY KEY, file_path TEXT, mtime_ns INTEGER, metadata TEXT)')
        return {r['id']:{'mtime_ns':r['mtime_ns'],'metadata':json.loads(r['metadata'])} for r in db.execute('SELECT * FROM experiment_index')}


def index_run(id,path,mtime_ns,metadata):
    with connection() as db:
        db.execute('INSERT OR REPLACE INTO experiment_index VALUES(?,?,?,?)',(id,str(path),mtime_ns,json.dumps(metadata,ensure_ascii=False)))
