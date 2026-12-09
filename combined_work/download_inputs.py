"""Download the exact public input CSVs and verify the recorded SHA256 hashes."""
from pathlib import Path
import concurrent.futures, hashlib, json, urllib.request, time

ROOT=Path(__file__).resolve().parent.parent
COMMIT='79a01456a90f5030e040ff8e0d0dcbee849b993d'
BASE=f'https://raw.githubusercontent.com/hmiaozh/MITJuniorLab/{COMMIT}/HiggsTo4L/'
MANIFEST=ROOT/'working/sfos_normalized/prepared_manifest.json'
DEST=ROOT/'raw_input'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def fetch(item):
    rel=item['path'].replace('\\','/')
    dest=DEST/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists() or digest(dest)!=item['sha256']:
        tmp=dest.with_suffix('.part')
        for attempt in range(3):
            try:
                with urllib.request.urlopen(BASE+rel,timeout=120) as src,tmp.open('wb') as f:
                    for block in iter(lambda:src.read(1024*1024),b''):f.write(block)
                if digest(tmp)!=item['sha256']:raise ValueError('SHA256 mismatch: '+rel)
                tmp.replace(dest)
                break
            except Exception:
                if attempt==2:raise
    record={'path':rel,'sha256':digest(dest),'size':dest.stat().st_size,'url':BASE+rel}
    print(json.dumps(record),flush=True)
    return record

if __name__=='__main__':
    items=json.loads(MANIFEST.read_text())['raw_files']
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(fetch,items))
    (DEST/'input_audit.json').write_text(json.dumps({'commit':COMMIT,'files':results},indent=2))
    print('All public inputs verified.',flush=True)
