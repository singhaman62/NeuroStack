"""Algorithm regression tests for both graph selection strategies."""
import random
import unittest
from neurostack.native import NativeIndex

class DiversityTests(unittest.TestCase):
    def test_exact_results_identical_between_strategies(self):
        rng=random.Random(7);vectors=[[rng.uniform(-1,1) for _ in range(16)] for _ in range(120)]
        q=[rng.uniform(-1,1) for _ in range(16)]
        a=NativeIndex(16,m=8,ef_construction=32,diversity=False)
        b=NativeIndex(16,m=8,ef_construction=32,diversity=True)
        try:
            for i,v in enumerate(vectors):
                a.upsert(i,v);b.upsert(i,v)
            self.assertEqual(a.search(q,10),b.search(q,10))
            both=[]
            for x in (a,b):
                hits=x.search(q,10,True,120)
                self.assertEqual(len(hits),10)
                self.assertEqual(len({h["id"] for h in hits}),10)
                x.upsert(0,q);x.erase(1)
                self.assertEqual(x.search(q,1,False)[0]["id"],0)
                self.assertNotIn(1,{h["id"] for h in x.search(q,120,True,120)})
                both.append(x.search(q,5))
            self.assertEqual(*both)
        finally:
            a.close();b.close()

    def test_diversity_seeded_build_is_deterministic(self):
        rng=random.Random(17);vectors=[[rng.gauss(0,1) for _ in range(8)] for _ in range(90)]
        q=[rng.gauss(0,1) for _ in range(8)]
        def build():
            x=NativeIndex(8,m=4,ef_construction=16,diversity=True)
            try:
                for i,v in enumerate(vectors):x.upsert(i,v)
                return x.search(q,5,True,12)
            finally:x.close()
        self.assertEqual(build(),build())
