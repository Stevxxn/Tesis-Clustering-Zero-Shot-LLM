import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from _helpers import cargar
m=cargar('06_comparar_embedders')
class TestResultados(unittest.TestCase):
    def test_pareada(self):
        p,r,d,n=m.pareada([0]*5,[1]*5);self.assertEqual((p,r,d,n),(.0625,1.,1.,5));self.assertEqual(m.pareada([1]*5,[0]*5)[2],-1);self.assertEqual(m.pareada([1],[1]),(1.,0.,0.,0))
    def test_holm(self):np.testing.assert_allclose(m.holm([.03,.01,.04]),[.06,.03,.06])
    def test_carga(self):
        with tempfile.TemporaryDirectory() as t,patch.object(m,'ROOT',Path(t)):
            for emb in m.MODELOS:
                rows=[]
                for ds in range(5):
                    for esc in range(3):
                        for seed in m.SEMILLAS:
                            for alg,prompt in [(f'base{i}','no_aplica') for i in range(6)]+[(f'LLM-{i}',p) for i in range(4) for p in ['con_rol','sin_rol']]:
                                rows.append(dict(Embedder=emb,Dataset=f'ds{ds}_500',Escenario=esc,Semilla=seed,Algoritmo=alg,Prompt=prompt,ARI=.1,AMI=.2,Silhouette=.3,Tiempo_s=1,N=6,K=2,Distribucion_Real='[3,3]',Cardinalidad_Objetivo='[3,3]'))
                path=Path(t)/emb/'metricas_consolidadas.csv';path.parent.mkdir();pd.DataFrame(rows).to_csv(path,index=False)
            self.assertEqual(len(m.cargar()),3150);d=pd.read_csv(path);d.iloc[-1]=d.iloc[0];d.to_csv(path,index=False)
            with self.assertRaises(ValueError):m.cargar()
