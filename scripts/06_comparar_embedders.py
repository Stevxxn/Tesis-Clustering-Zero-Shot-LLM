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

ROOT = Path(__file__).resolve().parents[1] / 'resultados' / 'v0.11'
MODELOS = ['sbert','e5_base','bge_large']
METRICAS = ['ARI','AMI','Silhouette']
KEYS = ['Dataset','Escenario','Semilla','Algoritmo','Prompt']
SEMILLAS = {42,123,2024,7,99}

def guardar(df, out, nombre, index=False):
    df.to_csv(out/nombre, index=index, encoding='utf-8-sig')

def cargar():
    frames=[]
    for m in MODELOS:
        d=pd.read_csv(ROOT/m/'metricas_consolidadas.csv')
        if len(d)!=1050 or d.duplicated(KEYS).any() or set(d.Embedder)!={m} or not np.isfinite(d[METRICAS+["Tiempo_s"]].to_numpy()).all():
            raise ValueError(f'CSV inválido: {m}')
        if not d.groupby(['Dataset','Escenario','Algoritmo','Prompt']).Semilla.apply(lambda s:set(s)==SEMILLAS).all():
            raise ValueError(f'Semillas incompletas: {m}')
        if d.Prompt.value_counts().to_dict() != {"no_aplica":450,"con_rol":300,"sin_rol":300} or not d.groupby(["Dataset","Escenario","Semilla"]).size().eq(14).all():
            raise ValueError(f"Configuraciones incompletas: {m}")
        if not (d.Tiempo_s>0).all() or not (d.Algoritmo.str.startswith("LLM-")==d.Prompt.ne("no_aplica")).all():
            raise ValueError(f"Tiempos o prompts inválidos: {m}")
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
    guardar(llm.groupby(['Embedder','LLM','Metodo','Prompt'])[METRICAS].mean().reset_index(),out,'tabla_llm_metodo.csv')
    rows=[]
    for factor,a,b in [('LLM','QWEN','GEMMA'),('Metodo','Greedy','MILP'),('Prompt','sin_rol','con_rol')]:
        for met in METRICAS:
            x=llm.groupby(['Familia',factor])[met].mean().unstack(); p,r,delta,n=pareada(x[a],x[b]); rows.append(dict(Factor=factor,Metrica=met,A=a,B=b,N_bloques=len(x),N_no_cero=n,Delta_B_menos_A=delta,Rango_biserial=r,p=p))
    t=pd.DataFrame(rows);t['p_Holm']=holm(t.p);t['Significativo_005']=t.p_Holm<.05;guardar(t[t.Factor!='Prompt'],out,'wilcoxon_llm_metodo.csv');guardar(t[t.Factor=='Prompt'],out,'wilcoxon_prompts.csv')
    guardar(llm.groupby(['Familia','Prompt'])[METRICAS].mean().reset_index(),out,'bloques_prompts.csv')
    guardar(llm.groupby(['Embedder','Prompt'])[METRICAS].mean().reset_index(),out,'tabla_prompts.csv')
    p=llm.pivot(index=['Embedder']+KEYS[:-1],columns='Prompt',values=METRICAS)
    delta=p.xs('con_rol',axis=1,level=1)-p.xs('sin_rol',axis=1,level=1)
    guardar(delta,out,'diferencias_prompts_con_menos_sin.csv',True)

def tiempos(d,out):
    guardar(d.groupby(['Embedder','Algoritmo','Prompt']).Tiempo_s.agg(['mean','std','count']).reset_index(),out,'tiempos_clustering.csv')
    rows=[]
    for m in MODELOS:
        path=ROOT/m/'benchmark_vectorizacion'/'tiempos_vectorizacion.csv'
        if not path.exists():
            print(f'[AVISO] Sin benchmark v0.11: {m}'); continue
        log=pd.read_csv(path)
        ok=log[(log.Modo=='completo')&(log.Etapa=='total')&(log.Elemento=='OK')]
        if ok.empty: continue
        run=ok.iloc[-1]; r=log[log.Run_ID==run.Run_ID]; v=r[r.Etapa=='vectorizacion'].copy()
        v['Tipo']=v.Elemento.str.replace(chr(92),'/',regex=False).str.split('/').str[0]
        expected={'embeddings':(10,28000),'prototipos':(100,560),'prototipos_sin_rol':(100,560)}
        if set(r.Embedder)!={m} or len(v)!=210 or v.Elemento.nunique()!=210 or v.Textos.sum()!=29120 or not np.isfinite(r.Tiempo_s).all() or not (r.Tiempo_s>0).all() or len(r[r.Etapa=='carga'])!=1:
            raise ValueError(f'Benchmark inválido: {m}')
        for tipo,(n,nt) in expected.items():
            q=v[v.Tipo==tipo]
            if len(q)!=n or q.Textos.sum()!=nt: raise ValueError(f'Benchmark incompleto: {m}/{tipo}')
        rows.append(dict(Embedder=m,Run_ID=run.Run_ID,Vectores=29120,Matrices=210,Carga_s=r.loc[r.Etapa=='carga','Tiempo_s'].sum(),Documentos_s=v.loc[v.Tipo=='embeddings','Tiempo_s'].sum(),Con_rol_s=v.loc[v.Tipo=='prototipos','Tiempo_s'].sum(),Sin_rol_s=v.loc[v.Tipo=='prototipos_sin_rol','Tiempo_s'].sum(),Vectorizacion_s=v.Tiempo_s.sum(),Total_s=run.Tiempo_s,Vectores_s=29120/v.Tiempo_s.sum()))
    if rows:
        guardar(pd.DataFrame(rows),out,'tiempos_vectorizacion_comparados.csv')
    if len(rows)!=3: print('[AVISO] Comparación de benchmarking incompleta')


def graficas(d,out):
    g=out/'graficas';g.mkdir(exist_ok=True)
    d=d.copy()
    d['Configuracion']=d.Algoritmo+d.Prompt.map({'no_aplica':'','con_rol':' [con rol]','sin_rol':' [sin rol]'})
    for met in METRICAS:
        x=d.groupby(['Configuracion','Embedder'])[met].mean().unstack()[MODELOS]
        ax=x.plot.bar(figsize=(12,6));ax.set_ylabel(met);ax.set_title(f'{met}: media descriptiva por algoritmo');ax.grid(axis='y',alpha=.25);ax.figure.tight_layout();ax.figure.savefig(g/f'comparativa_{met}.png',dpi=200);plt.close(ax.figure)
        x=d[d.Prompt!='no_aplica'].groupby(['Embedder','Prompt'])[met].mean().unstack()[['sin_rol','con_rol']]
        ax=x.plot.bar(rot=0);ax.set_ylabel(met);ax.set_title(f'{met}: comparación de prompts');ax.figure.tight_layout();ax.figure.savefig(g/f'prompts_{met}.png',dpi=200);plt.close(ax.figure)
    x=d.groupby(['Familia','Embedder']).ARI.mean().unstack()[MODELOS]
    fig,ax=plt.subplots(figsize=(7,5));im=ax.imshow(x,aspect='auto',cmap='viridis');ax.set_xticks(range(3),MODELOS);ax.set_yticks(range(len(x)),x.index)
    for i in range(len(x)):
        for j in range(3): ax.text(j,i,f'{x.iloc[i,j]:.3f}',ha='center',va='center',color='white' if x.iloc[i,j]<(x.to_numpy().min()+x.to_numpy().max())/2 else 'black')
    fig.colorbar(im,ax=ax,label='ARI medio');fig.tight_layout();fig.savefig(g/'mapa_calor_ARI.png',dpi=200);plt.close(fig)

def main():
    d=cargar();out=ROOT/'comparativa_embedders';out.mkdir(parents=True,exist_ok=True)
    guardar(d,out,'metricas_consolidadas.csv')
    guardar(d.groupby(['Embedder','Dataset','Escenario','Algoritmo','Prompt'])[METRICAS].agg(['mean','std']),out,'tabla_media_std.csv',True)
    guardar(d.groupby(['Embedder','Algoritmo','Prompt'])[METRICAS].mean().reset_index(),out,'tabla_global.csv')
    guardar(d.groupby(['Embedder','Escenario','Algoritmo','Prompt'])[METRICAS].mean().reset_index(),out,'tabla_escenarios.csv')
    inferencia(d,out);tiempos(d,out);graficas(d,out)
    (out/'notas_metodologicas.txt').write_text('Análisis exploratorio: cinco familias de datasets como bloques, no 3150 observaciones independientes. Friedman asintótico con N pequeño; Wilcoxon bilateral exacto por enumeración de signos, ceros excluidos. Holm separado para 3 omnibus, 9 contrastes embedder y 9 contrastes LLM/método/prompt (corrección conjunta antes de separar archivos). Delta y rango biserial positivos favorecen B. Prompt: A=sin_rol, B=con_rol; cambia también la introducción, no se aísla el rol. Con cinco bloques el mínimo p bilateral exacto es 0.0625. No significancia no implica equivalencia. Silhouette se calcula en espacios distintos. Tiempos de clustering descriptivos, incluyen registros reutilizados. Benchmark de vectorización descriptivo: última corrida completa por modelo, 210 matrices y 29120 vectores; no pruebas inferenciales de tiempo. Desviaciones por celda entre semillas; no intervalos de confianza. Las comparaciones de embedders ponderan por igual las 14 configuraciones, incluyendo ambas variantes LLM. Los contrastes LLM/método/prompt promedian los demás factores; no prueban interacciones. Los módulos 04 y 06 usan diferencias con_rol menos sin_rol.\n',encoding='utf-8')
    print(f'[OK] {len(d)} registros; 5 bloques; resultados: {out}')

if __name__=='__main__':
    t=time.perf_counter();status='ERROR'
    try:
        main();status='OK'
    finally:
        elapsed=time.perf_counter()-t;out=ROOT/'comparativa_embedders';out.mkdir(parents=True,exist_ok=True)
        with (out/'tiempos_ejecucion.txt').open('a',encoding='utf-8') as f: f.write(f'[{datetime.now().isoformat(timespec="seconds")}] Módulo 6 | {status} | TOTAL: {elapsed:.6f} s\n')
        print(f'Tiempo global módulo 6: {elapsed:.4f} s ({status})')
