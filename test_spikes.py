import unittest
from spikes import Predictor,drive,random,episode,evaluate

class Tests(unittest.TestCase):
    def test_identity_and_reversal(self):
        for sign in (-1,1):
            p=Predictor()
            rng=random.Random(1)
            for a in (-1,0,1):
                for _ in range(20):
                    p.learn(('motor',a),a*sign)
            for gap in (-1,0,1):
                self.assertEqual(drive(p,gap,rng),gap*sign)
            self.assertGreater(p.spikes,0)

    def test_frozen(self):
        import copy
        p=Predictor()
        rng=random.Random(3)
        for _ in range(100):
            episode(p,9,rng.randrange(0,9,2),rng.choice([-1,1]),rng,True)
        before=copy.deepcopy(p.weights)
        self.assertEqual(evaluate(p,15,range(15),1),1)
        self.assertEqual(before,p.weights)
        p.weights={k:v for k,v in p.weights.items() if k[0]=='motor'}
        self.assertLess(evaluate(p,15,range(15),1),1)

if __name__=='__main__':
    unittest.main()
