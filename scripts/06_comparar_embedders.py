from pathlib import Path
import time
from datetime import datetime
import pandas as pd
ROOT = Path(__file__).resolve().parents[1] / "resultados"

def main():
    keys = ['Dataset','Escenario','Semilla','Algoritmo']
    frames=[]
    for model in ('sbert','e5_base','bge_large'):
        df=pd.read_csv(ROOT/model/'metricas_consolidadas.csv')
        assert len(df)==750 and not df.duplicated(keys).any()
        assert set(df.Embedder)=={model}
        frames.append(df)
    assert all(set(map(tuple,f[keys].to_numpy()))==set(map(tuple,frames[0][keys].to_numpy())) for f in frames)
    all_df=pd.concat(frames,ignore_index=True)
    out=ROOT/'comparativa_embedders'; out.mkdir(exist_ok=True)
    all_df.to_csv(out/'metricas_consolidadas.csv',index=False)
    metrics=['ARI','AMI','NMI','Silhouette','Tiempo_s']
    all_df.groupby(['Embedder','Dataset','Escenario','Algoritmo'])[metrics].agg(['mean','std']).to_csv(out/'tabla_media_std.csv')
    all_df.groupby(['Embedder','Algoritmo'])[metrics].mean().to_csv(out/'tabla_global.csv')
    print('Registros:',len(all_df))

if __name__ == "__main__":
    t = time.perf_counter()
    status = "ERROR"
    try:
        main()
        status = "OK"
    finally:
        elapsed = time.perf_counter()-t
        out = ROOT / "comparativa_embedders"
        out.mkdir(parents=True, exist_ok=True)
        with (out / "tiempos_ejecucion.txt").open("a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] Módulo 6 | {status} | TOTAL: {elapsed:.6f} s\n")
        print(f"Tiempo global módulo 6: {elapsed:.4f} s ({status})")
