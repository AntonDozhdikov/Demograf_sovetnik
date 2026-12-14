import os, json, hashlib, random, tempfile
from pathlib import Path
import numpy as np

def plain(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,Path): return str(value)
    if isinstance(value,set): return sorted(value)
    raise TypeError(type(value).__name__)

def dumps(x):
    return json.dumps(x,default=plain,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def atomic(path, content):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(content if isinstance(content,bytes) else content.encode())
        f.flush(); os.fsync(f.fileno())
    os.replace(f.name,path)

def write(path,x): atomic(path,dumps(x))
def read(path): return json.loads(Path(path).read_text('utf-8'))
def sha(x): return hashlib.sha256(x).hexdigest()
def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(test,reason):
    if not test: raise ValueError(reason)
