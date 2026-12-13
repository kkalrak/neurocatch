import tempfile
import unittest
from unittest.mock import Mock
from adaptive import *


class AdaptiveTest(unittest.TestCase):
    def test_resume_and_switch(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'memory.json'
            data=load_memory(path)
            old=data['games']
            g.clock=Mock()
            result=run(data,100,learn=True,show=True,limit=1050)
            self.assertEqual(result[6],1)
            save(data,path)
            loaded=load_memory(path)
            self.assertEqual(data,loaded)
            self.assertEqual(loaded['games'],old+1)
            run(loaded,101,learn=True,limit=200)
            self.assertNotEqual(data['shots'],loaded['shots'])

    def test_evaluation(self):
        data=load_memory(ROOT/'training.json')
        before=json.dumps(data)
        self.assertEqual(run(data,100,switch=False)[6],0)
        self.assertEqual(run(data,100)[6],1)
        self.assertEqual(json.dumps(data),before)

    def test_information(self):
        self.assertGreater(value(1,1,0,1),value(50,50,0,1))
        self.assertAlmostEqual(value(1,1,0,1),math.log(2)-0.5)
