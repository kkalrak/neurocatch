import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock
from dream import BASE, Dreamer, load_pair, store_pair, run, g, H


class WorldTests(unittest.TestCase):
    def test_grid(self):
        b,w=load_pair(BASE)
        self.assertEqual(len(w.table),47*21)
        self.assertEqual(w.velocity('incoming'),(0,6))
        for dx in (-36,0,36):
            for expected,actual in zip(w.risks(b,dx,-60),w.recall(dx,-60)):
                self.assertAlmostEqual(expected,actual)
        left,stay,right=w.recall(0,-60)
        self.assertLess(max(left,right),stay)

    def test_freeze(self):
        b,w=load_pair(BASE)
        before=w.motion['incoming'].copy()
        a=Dreamer(b,w,500,'dream',verify=True)
        run(a.data,500,controller=a)
        self.assertEqual(w.motion['incoming'],before)
        self.assertGreater(a.trajectory_errors['incoming'][2],0)
        self.assertEqual(a.trajectory_errors['incoming'][0],0)
        self.assertGreater(a.changed,0)

    def test_resume(self):
        g.clock=Mock()
        b,w=load_pair(BASE)
        a=Dreamer(b,w,6012,'dream',True)
        run(a.data,6012,controller=a,learn=True,show=True,limit=1050)
        b.rest()
        w.rest(b)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'pair.json'
            store_pair(b,w,path)
            b2,w2=load_pair(path)
            self.assertEqual(vars(b),vars(b2))
            self.assertEqual(vars(w),vars(w2))
            a=Dreamer(b2,w2,6013,'dream')
            run(a.data,6013,controller=a,limit=400)
