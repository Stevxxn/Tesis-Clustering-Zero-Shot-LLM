import unittest
from _helpers import cargar
m = cargar('02_prototipos_llm', ('groq','openai','torch','sentence_transformers','dotenv'))
class TestPrompts(unittest.TestCase):
    def test_misma_muestra_y_reglas(self):
        a,b=[m.construir_prompt_zero_shot(['hello\nworld','x'*400],4,v) for v in ('con_rol','sin_rol')]
        self.assertEqual(a.split('Rules:',1)[1],b.split('Rules:',1)[1])
        self.assertIn('expert data scientist',a); self.assertNotIn('expert data scientist',b)
        self.assertIn('hello world',b); self.assertNotIn('x'*301,b)
    def test_variante_invalida(self):
        with self.assertRaises(ValueError): m.construir_prompt_zero_shot(['x'],2,'otra')
