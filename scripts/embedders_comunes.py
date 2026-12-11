from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
ROOT = Path(__file__).resolve().parents[1] / 'datos_tesis'
MODELOS = {'sbert': ('sentence-transformers/all-MiniLM-L6-v2',384,32,''), 'e5_base': ('intfloat/e5-base-v2',768,16,'query: '), 'bge_large': ('BAAI/bge-large-en-v1.5',1024,8,'')}
def seleccion(nombre):
    return list(MODELOS) if nombre == 'todos' else [nombre]
def carpeta(nombre):
    return ROOT if nombre == 'sbert' else ROOT / 'embedders' / nombre
def validar(path,n,dim):
    x=np.load(path,allow_pickle=False)
    if x.shape != (n,dim) or x.dtype != np.float32 or not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5):
        raise ValueError(f'Matriz invalida: {path}; revisar sin sobrescribir')
def vectorizar(nombre, trabajos, registrar):
    repo,dim,batch,prefix=MODELOS[nombre]
    pendientes=[]
    for textos,path in trabajos:
        if path.exists():
            validar(path,len(textos),dim)
            print(f'[OK existente] {path}')
        else: pendientes.append((textos,path))
    if not pendientes: return
    import time
    torch.set_num_threads(4)
    t=time.perf_counter(); model=SentenceTransformer(repo,device='cpu')
    registrar(f'{nombre} | carga: {time.perf_counter()-t:.6f} s')
    for textos,path in pendientes:
        t=time.perf_counter()
        x=model.encode([prefix+s for s in textos],batch_size=batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True)
        elapsed=time.perf_counter()-t
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp.npy'); np.save(tmp,x); validar(tmp,len(textos),dim); tmp.replace(path)
        registrar(f'{nombre} | {path.name} | {x.shape}: {elapsed:.6f} s')
        print(f'[OK] {path} | {elapsed:.3f} s')
