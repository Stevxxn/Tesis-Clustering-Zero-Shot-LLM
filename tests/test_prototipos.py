import unittest,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
from _helpers import cargar
m=cargar('02_prototipos_llm',('groq','openai','torch','sentence_transformers','dotenv'))
def proto(desc='Football teams compete in national leagues.',cid=0):
    return dict(cluster_id=cid,theme_name='Sports',description=desc)
class TestPrototipos(unittest.TestCase):
    def test_relleno(self):
        for d in ['Generic description','This is a generic class','Description of this cluster','Concise semantic description of 1-2 sentences','Placeholder','N/A','This class contains various unrelated documents','Esta clase es genérica','Descripción genérica',None,'',42]:
            with self.subTest(d=d),self.assertRaises(ValueError): m.validar_prototipos([proto(d)],1)
    def test_validos(self):
        for d in ['Football teams compete in national leagues.','Documents discussing football, basketball and sporting competitions','This class contains documents about science and technology.']:
            self.assertEqual(m.validar_prototipos([proto(d)],1)[0],[d])
    def test_ids_y_cantidad(self):
        for x,k in [([proto(),proto()],2),([proto(),proto(cid=1)],2),([proto(cid=True)],1),([proto(cid=3)],1),([proto(),proto(cid=1)],1),([],1)]:
            with self.subTest(x=x,k=k),self.assertRaises(ValueError):m.validar_prototipos(x,k)
    def test_json(self):
        s=json.dumps({'prototypes':[proto()]});self.assertEqual(m.parsear_prototipos('```json\n'+s+'\n```',1)[1],[proto()])
        with self.assertRaises(ValueError):m.parsear_prototipos('{bad',1)
    def test_reintentos_y_log(self):
        for fn in [m.consultar_qwen_groq,m.consultar_gemma_local]:
            with self.subTest(fn=fn.__name__),tempfile.TemporaryDirectory() as t,patch.object(m,'ARCHIVO_TIEMPOS',str(Path(t)/'tiempos.txt')),patch.object(m.time,'sleep'):
                c=MagicMock();c.chat.completions.create.side_effect=[SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=s))],usage=None) for s in ['{bad',json.dumps({'prototypes':[proto()]})]]
                self.assertEqual(fn(c,'prompt',1)[0],[proto()['description']]);self.assertEqual(c.chat.completions.create.call_count,2)
                rows=[json.loads(l) for l in (Path(t)/'intentos_llm.jsonl').read_text().splitlines()];self.assertEqual([r['estado'] for r in rows],['ERROR','OK']);self.assertEqual(rows[0]['respuesta_invalida'],'{bad')
