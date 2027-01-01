import os,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'studies/models/rag_upgrade'))
from contextual_reader import ContextualReader,legal_span
class SpanTests(unittest.TestCase):
    def test_legal_outer_sum_not_independent_argmax(self):
        st=np.array([0.,0.,8.,1.,0.]);en=np.array([0.,100.,1.,9.,0.])
        self.assertEqual(legal_span(st,en,[1,2,3,4]),(1,1,100.))
        en[1]=0.
        self.assertEqual(legal_span(st,en,[1,2,3,4]),(2,3,17.))
    def test_limit_and_order(self):
        st=np.array([0.,9.,0.,0.,0.,0.,0.]);en=np.array([0.,0.,0.,0.,0.,0.,10.])
        a,b,s=legal_span(st,en,[1,2,3,4,5,6],max_span_tokens=2)
        self.assertLessEqual(a,b);self.assertLess(b-a,2)
        self.assertIsNone(legal_span(st,en,[]))
    def test_pinned_actual_cpu_inference_and_source_verification(self):
        model_dir=os.environ.get('RAG_QA_MODEL_DIR')
        if not model_dir:self.skipTest('Set RAG_QA_MODEL_DIR to local pinned checkpoint')
        r=ContextualReader(Path(model_dir))
        text='The East Hall library opened in May 2018. The archive is in Chennai.'
        a=r.read('When did the library open?',[{'doc':4,'text':text}])
        self.assertEqual(a['doc'],4)
        self.assertEqual(a['quote'],text[a['start']:a['end']])
        self.assertIn('2018',a['quote'])
        self.assertGreater(a['margin'],0)
        bad=r.read('When was the satellite launched?',[{'doc':4,'text':text}])
        self.assertLess(bad['margin'],a['margin'])
        self.assertIsNone(r.read('When did it open?',[]))
        with self.assertRaises(ValueError):r.read('a'*251,[{'doc':0,'text':text}])
if __name__=='__main__':unittest.main()
