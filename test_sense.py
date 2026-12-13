import unittest
from unittest.mock import Mock,patch
from tempfile import TemporaryDirectory
from pathlib import Path
from sense import Sense,episode,pg,g,ROOT


class SenseTests(unittest.TestCase):
    def test_static(self):
        s=Sense()
        img=pg.Surface((480,640))
        img.fill((240,241,242))
        pg.draw.rect(img,(41,17,45),(30,30,12,18))
        s.observe(img)
        s.predict(0)
        s.observe(img.copy())
        self.assertEqual((s.err,s.still,s.focus),(0,0,None))

    def test_forecast_and_freeze(self):
        model=Sense.load(ROOT/'sense_start.json')
        import copy
        before=copy.deepcopy(model.hist)
        _,_,err,baseline,_=episode(model,930,100,False)
        self.assertLess(err,baseline)
        self.assertEqual(model.hist,before)

    def test_demo_and_resume(self):
        m=Sense()
        with patch.object(g,'clock',Mock()),patch.object(g,'screen',pg.Surface((480,640))):
            episode(m,10000,120,True,pg.Surface((1000,720)))
        self.assertEqual(m.steps,120)
        with TemporaryDirectory() as d:
            path=Path(d)/'m.json'
            m.save(path)
            m2=Sense.load(path)
            self.assertEqual(m.hist,m2.hist)
            episode(m2,987,10,True)
            self.assertEqual(m2.steps,130)
