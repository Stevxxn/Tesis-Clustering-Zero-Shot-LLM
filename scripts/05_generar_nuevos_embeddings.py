"""Reutiliza corpus y descripciones originales; no consulta LLMs."""
import argparse
import csv
from datetime import datetime
from uuid import uuid4
from contextlib import contextmanager
import json
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1] / 'datos_tesis'
MODELOS = {'sbert': ('sentence-transformers/all-MiniLM-L6-v2', 384, 32, ''),
           'e5_base': ('intfloat/e5-base-v2', 768, 16, 'query: '),
           'bge_large': ('BAAI/bge-large-en-v1.5', 1024, 8, '')}
DATASETS = [f'{d}_{s}' for d in ('ag_news','emotion','multiclass_sentiment','sst5','yahoo_answers') for s in ('500','desb')]
SEMILLAS = [42,123,2024,7,99]

def leer(p):
    return json.loads(p.read_text(encoding='utf-8'))

def main():
    global_start = time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument('--embedder', choices=MODELOS, required=True)
    p.add_argument('--piloto', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(4)
    repo, dim, batch, prefix = MODELOS[args.embedder]
    out = ROOT.parent / 'resultados' / args.embedder
    if args.embedder == 'sbert':
        out = out / 'benchmark_vectorizacion'
    out.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    mode = 'piloto' if args.piloto else 'completo'
    log = out / 'tiempos_ejecucion.txt'
    csv_path = out / 'tiempos_vectorizacion.csv'
    def record(stage, name, elapsed, n=0):
        stamp = datetime.now().isoformat(timespec='seconds')
        rate = n / elapsed if n and elapsed else ''
        with log.open('a', encoding='utf-8') as f:
            f.write(f'[{stamp}] Módulo 5 | {run_id} | {mode} | {stage} | {name}: {elapsed:.6f} s\n')
        header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open('a', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            if header:
                w.writerow(['Fecha','Run_ID','Embedder','Modo','Etapa','Elemento','Tiempo_s','Textos','Textos_s'])
            w.writerow([stamp,run_id,args.embedder,mode,stage,name,elapsed,n,rate])
    @contextmanager
    def total():
        status = 'ERROR'
        try:
            yield
            status = 'OK'
        finally:
            record('total',status,time.perf_counter()-global_start)
    with total():
        ejecutar(args, repo, dim, batch, prefix, record)

def ejecutar(args, repo, dim, batch, prefix, record):
    t = time.perf_counter()
    model = SentenceTransformer(repo, device='cpu', local_files_only=True)
    record('carga',repo,time.perf_counter()-t)
    dest = ROOT / 'embedders' / args.embedder
    if args.embedder == 'sbert':
        dest = ROOT / 'embedders' / 'sbert_benchmark'
    # SBERT de referencia permanece intacto; se guardan copias para medir el mismo flujo.
    def encode(texts, path=None, name=None):
        t = time.perf_counter()
        x = model.encode([prefix + s for s in texts], batch_size=batch, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
        elapsed = time.perf_counter()-t
        assert x.shape == (len(texts),dim) and x.dtype == np.float32
        assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
        print(f'{len(texts)} textos | {x.shape} | {elapsed:.3f} s | {len(texts)/elapsed:.2f} docs/s', flush=True)
        record('vectorizacion', name or str(path.relative_to(dest)), elapsed, len(texts))
        if path is not None:
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix('.tmp.npy')
            np.save(tmp,x)
            tmp.replace(path)
    if args.piloto:
        encode(leer(ROOT/'textos'/'textos_ag_news_500.json')[:500], name='ag_news_500')
        return
    for ds in DATASETS:
        texts = leer(ROOT/'textos'/f'textos_{ds}.json')
        labels = np.load(ROOT/'labels'/f'labels_{ds}.npy')
        assert len(texts)==len(labels)
        k = len(np.unique(labels))
        print(ds, flush=True)
        encode(texts,dest/'embeddings'/f'embeddings_{ds}.npy')
        for seed in SEMILLAS:
            for llm in ('qwen','gemma'):
                name = f'prototipos_{llm}_{ds}'
                rel = Path('prototipos')/f'semilla_{seed}'
                raw = leer(ROOT/rel/(name+'.json'))
                assert len(raw)==k
                encode([str(r['description']).strip() for r in raw],dest/rel/(name+'.npy'))
if __name__=='__main__':
    main()
