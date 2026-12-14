import unittest,tempfile
from pathlib import Path
import numpy as np
from _helpers import cargar
m=cargar('embedders_comunes',('torch','sentence_transformers'))
class TestEmbeddings(unittest.TestCase):
    def test_matrices(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.npy';x=np.eye(2,dtype=np.float32);np.save(p,x);m.validar(p,2,2)
            for a in [x.astype(float),x*2,x[:1],np.full((2,2),np.nan,dtype=np.float32)]:
                np.save(p,a)
                with self.assertRaises(ValueError):m.validar(p,2,2)
    def test_reutilizacion(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.npy';x=np.zeros((1,384),np.float32);x[0,0]=1;np.save(p,x);before=p.read_bytes();m.SentenceTransformer.reset_mock();m.vectorizar('sbert',[(['texto'],p)],lambda _:None);m.SentenceTransformer.assert_not_called();self.assertEqual(before,p.read_bytes())
