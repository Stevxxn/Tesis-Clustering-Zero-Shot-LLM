"""Comparación descriptiva e inferencia exploratoria por familia de dataset."""
from pathlib import Path
from datetime import datetime
from itertools import combinations
import time
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / 'resultados'
MODELOS = ['sbert','e5_base','bge_large']
METRICAS = ['ARI','AMI','NMI','Silhouette','Tiempo_s']
KEYS = ['Dataset','Escenario','Semilla','Algoritmo']
SEMILLAS = {42,123,2024,7,99}

def guardar(df, out, nombre, index=False):
    df.to_csv(out/nombre, index=index, encoding='utf-8-sig')

def cargar():
    frames=[]
    for m in MODELOS:
        d=pd.read_csv(ROOT/m/'metricas_consolidadas.csv')
        if len(d)!=750 or d.duplicated(KEYS).any() or set(d.Embedder)!={m} or not np.isfinite(d[METRICAS].to_numpy()).all():
            raise ValueError(f'CSV inválido: {m}')
        if not d.groupby(['Dataset','Escenario','Algoritmo']).Semilla.apply(lambda s:set(s)==SEMILLAS).all():
            raise ValueError(f'Semillas incompletas: {m}')
        frames.append(d.sort_values(KEYS).reset_index(drop=True))
    cols=KEYS+['N','K','Distribucion_Real','Cardinalidad_Objetivo']
    if any(not d[cols].equals(frames[0][cols]) for d in frames[1:]):
        raise ValueError('Diseño experimental no coincide')
    d=pd.concat(frames,ignore_index=True)
    d['Familia']=d.Dataset.str.replace(r'_(500|desb)$','',regex=True)
    if d.Familia.nunique()!=5 or d.Algoritmo.nunique()!=10: raise ValueError('Diseño incompleto')
    return d

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); result=np.empty(len(p)); result[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return result

def pareada(a,b):
    delta=np.round(np.asarray(b)-np.asarray(a),12); nz=delta[delta!=0]
    if not len(nz): return 1.,0.,float(np.mean(delta)),0
    # Enumeración exacta de signos, incluidos empates en rangos absolutos.
    ranks=rankdata(abs(nz)); obs=abs(np.sum(np.sign(nz)*ranks)); sums=[0.]
    for r in ranks: sums=[x-r for x in sums]+[x+r for x in sums]
    p=np.mean(np.abs(sums)>=obs-1e-10)
    return float(p),float(np.sum(np.sign(nz)*ranks)/sum(ranks)),float(np.mean(delta)),len(nz)

def inferencia(d,out):
    # Cada familia tiene peso igual; escenarios, semillas y algoritmos se agregan.
    bloques=d.groupby(['Familia','Embedder'])[METRICAS].mean().reset_index()
    guardar(bloques,out,'bloques_dataset.csv')
    omnibus=[]; pares=[]
    for met in METRICAS:
        x=bloques.pivot(index='Familia',columns='Embedder',values=met)[MODELOS]
        if np.all(x.to_numpy()==x.to_numpy()[:,[0]]): stat,p=0.,1.
        else: stat,p=friedmanchisquare(*(x[m] for m in MODELOS))
        omnibus.append(dict(Metrica=met,N_bloques=len(x),Chi2=stat,p=p,Kendall_W=stat/(len(x)*2)))
        for a,b in combinations(MODELOS,2):
            p,r,delta,n=pareada(x[a],x[b]); pares.append(dict(Metrica=met,A=a,B=b,N_bloques=len(x),N_no_cero=n,Delta_B_menos_A=delta,Rango_biserial=r,p=p))
    for rows,nombre in [(omnibus,'friedman.csv'),(pares,'wilcoxon_embedders.csv')]:
        t=pd.DataFrame(rows); t['p_Holm']=holm(t.p); t['Significativo_005']=t.p_Holm<.05; guardar(t,out,nombre)
    # Contrastes LLM y optimizador: promediar los otros factores dentro de familia.
    llm=d[d.Algoritmo.str.startswith('LLM-')].copy()
    llm['LLM']=llm.Algoritmo.str.extract(r'\((QWEN|GEMMA)\)')
    llm['Metodo']=np.where(llm.Algoritmo.str.contains('MILP'),'MILP','Greedy')
    guardar(llm.groupby(['Embedder','LLM','Metodo'])[METRICAS].mean().reset_index(),out,'tabla_llm_metodo.csv')
    rows=[]
    for factor,a,b in [('LLM','QWEN','GEMMA'),('Metodo','Greedy','MILP')]:
        for met in METRICAS:
            x=llm.groupby(['Familia',factor])[met].mean().unstack(); p,r,delta,n=pareada(x[a],x[b]); rows.append(dict(Factor=factor,Metrica=met,A=a,B=b,N_bloques=len(x),N_no_cero=n,Delta_B_menos_A=delta,Rango_biserial=r,p=p))
    t=pd.DataFrame(rows);t['p_Holm']=holm(t.p);t['Significativo_005']=t.p_Holm<.05;guardar(t,out,'wilcoxon_llm_metodo.csv')

def tiempos(out):
    rows=[]
    for m in MODELOS:
        path=ROOT/m/('benchmark_vectorizacion/tiempos_vectorizacion.csv' if m=='sbert' else 'tiempos_vectorizacion.csv')
        if not path.exists(): print(f'[AVISO] Sin log de vectorización: {m}'); continue
        d=pd.read_csv(path); d=d[d.Modo=='completo']; ok=d[(d.Etapa=='total')&(d.Elemento=='OK')]
        if ok.empty: print(f'[AVISO] Sin corrida completa: {m}'); continue
        run=ok.iloc[-1]; v=d[(d.Run_ID==run.Run_ID)&(d.Etapa=='vectorizacion')];
        if len(v)!=110 or v.Textos.sum()!=28560: raise ValueError(f'Benchmark incompleto: {m}')
        rows.append(dict(Embedder=m,Vectores=int(v.Textos.sum()),Matrices=len(v),Vectorizacion_s=v.Tiempo_s.sum(),Total_s=run.Tiempo_s,Vectores_s=v.Textos.sum()/v.Tiempo_s.sum()))
    if rows: guardar(pd.DataFrame(rows),out,'tiempos_vectorizacion_comparados.csv')

def graficas(d,out):
    g=out/'graficas';g.mkdir(exist_ok=True)
    for met in METRICAS:
        x=d.groupby(['Algoritmo','Embedder'])[met].mean().unstack()[MODELOS]
        ax=x.plot.bar(figsize=(12,6));ax.set_ylabel(met);ax.set_title(f'{met}: media descriptiva por algoritmo');ax.grid(axis='y',alpha=.25);ax.figure.tight_layout();ax.figure.savefig(g/f'comparativa_{met}.png',dpi=200);plt.close(ax.figure)
    x=d.groupby(['Familia','Embedder']).ARI.mean().unstack()[MODELOS]
    fig,ax=plt.subplots(figsize=(7,5));im=ax.imshow(x,aspect='auto',cmap='viridis');ax.set_xticks(range(3),MODELOS);ax.set_yticks(range(len(x)),x.index)
    for i in range(len(x)):
        for j in range(3): ax.text(j,i,f'{x.iloc[i,j]:.3f}',ha='center',va='center',color='white' if x.iloc[i,j]<(x.to_numpy().min()+x.to_numpy().max())/2 else 'black')
    fig.colorbar(im,ax=ax,label='ARI medio');fig.tight_layout();fig.savefig(g/'mapa_calor_ARI.png',dpi=200);plt.close(fig)

def main():
    d=cargar();out=ROOT/'comparativa_embedders';out.mkdir(parents=True,exist_ok=True)
    guardar(d,out,'metricas_consolidadas.csv')
    guardar(d.groupby(['Embedder','Dataset','Escenario','Algoritmo'])[METRICAS].agg(['mean','std']),out,'tabla_media_std.csv',True)
    guardar(d.groupby(['Embedder','Algoritmo'])[METRICAS].mean().reset_index(),out,'tabla_global.csv')
    guardar(d.groupby(['Embedder','Escenario','Algoritmo'])[METRICAS].mean().reset_index(),out,'tabla_escenarios.csv')
    inferencia(d,out);tiempos(out);graficas(d,out)
    (out/'notas_metodologicas.txt').write_text('Análisis exploratorio: cinco familias de datasets como bloques, no 2250 observaciones independientes. Friedman asintótico con N pequeño; Wilcoxon exacto por enumeración de signos, ceros excluidos. Holm separado para 5 omnibus, 15 contrastes embedder y 10 contrastes LLM/método. Delta y rango biserial positivos favorecen B en métricas de calidad, negativos en tiempo. Con cinco bloques el mínimo p bilateral exacto es 0.0625. No significancia no implica equivalencia. Silhouette se calcula en espacios distintos. Tiempos de vectorización: una corrida por modelo, descriptivos. Las desviaciones por celda son entre semillas; no intervalos de confianza.\n',encoding='utf-8')
    print(f'[OK] {len(d)} registros; 5 bloques; resultados: {out}')

if __name__=='__main__':
    t=time.perf_counter();status='ERROR'
    try:
        main();status='OK'
    finally:
        elapsed=time.perf_counter()-t;out=ROOT/'comparativa_embedders';out.mkdir(parents=True,exist_ok=True)
        with (out/'tiempos_ejecucion.txt').open('a',encoding='utf-8') as f: f.write(f'[{datetime.now().isoformat(timespec="seconds")}] Módulo 6 | {status} | TOTAL: {elapsed:.6f} s\n')
        print(f'Tiempo global módulo 6: {elapsed:.4f} s ({status})')
