import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from plastic import Cortex,PlasticBody,ROOT,g,run,save


class PlasticTests(unittest.TestCase):
    def test_growth_and_pruning(self):
        b=Cortex()
        for _ in range(3):
            b.learn('shots',1,1)
        self.assertIn('1',b.units['shots'])
        for _ in range(241):
            b.learn('shots',8,0)
        self.assertNotIn('1',b.units['shots'])
        self.assertGreater(b.pruned,0)

    def test_protection(self):
        b=Cortex()
        for _ in range(12):
            b.learn('danger',1,1)
        for _ in range(250):
            b.learn('danger',9,0)
        self.assertIn('1',b.units['danger'])

    def test_rest(self):
        b=Cortex()
        for _ in range(200):
            b.learn('shots',1,1)
        before=b.clock.copy()
        b.rest()
        self.assertEqual((b.buffer,b.replayed,b.clock),([],192,before))

    def test_watch_and_resume(self):
        g.clock=Mock()
        b=Cortex.load(ROOT/'plastic_start.json')
        obj=PlasticBody(b,10)
        run(obj.data,10,learn=True,show=True,controller=obj,limit=1050)
        self.assertGreater(len(b.buffer),0)
        b.rest()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'save.json'
            save(vars(b),path)
            restored=Cortex.load(path)
            self.assertEqual(vars(restored),vars(b))
            obj=PlasticBody(restored,11)
            run(obj.data,11,controller=obj,limit=300)
            self.assertEqual(vars(restored),vars(b))
