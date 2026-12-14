import unittest,tempfile,shutil,subprocess,sys,json
from pathlib import Path
from _helpers import ROOT
class TestPipeline(unittest.TestCase):
    def test_reanudar(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);s=root/'scripts';s.mkdir();shutil.copy(ROOT/'scripts/main.py',s/'main.py')
            for n in ['01_generar_embeddings','02_prototipos_llm','07_validar_embeddings','03_correr_experimentos','04_analisis_y_pruebas','06_comparar_embedders']:
                (s/(n+'.py')).write_text('raise SystemExit(1)' if n.startswith('02') else 'print("OK")')
            cmd=[sys.executable,str(s/'main.py'),'--modo','completo'];run=lambda *a:subprocess.run(cmd+list(a),capture_output=True,text=True,timeout=60)
            self.assertEqual(run('--desde-cero','--simular').returncode,0);self.assertFalse((root/'resultados').exists())
            self.assertEqual(run('--desde-cero').returncode,1);p=root/'resultados/v0.11/checkpoint_pipeline.json';a=json.loads(p.read_text());self.assertEqual(a['completadas'],1)
            (s/'02_prototipos_llm.py').write_text('print("OK")');r=run('--reanudar');self.assertEqual(r.returncode,0,r.stderr);self.assertIn('OMITIDO',r.stdout);b=json.loads(p.read_text());self.assertEqual(b['completadas'],8);self.assertEqual(a['run_id'],b['run_id']);self.assertNotEqual(run('--reanudar').returncode,0)
