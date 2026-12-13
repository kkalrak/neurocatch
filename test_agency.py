import unittest
from unittest.mock import Mock, patch
from agency import Observer, experiment, g, pg


class AgencyTests(unittest.TestCase):
    def test_ambiguous(self):
        obs=Observer()
        x=80
        for a in [-1,1]*12:
            x+=6*a
            target,sign=obs.update([pg.Rect(x,y,20,20) for y in (80,220)],a)
        self.assertIsNone(target)
        self.assertEqual(sign,0)

    def test_constant_command(self):
        obs=Observer()
        for x in range(30):
            choice=obs.update([pg.Rect(100+x,80,20,20)],1)
        self.assertEqual(choice,(None,0))

    def test_switch_and_control(self):
        with patch.object(g,'clock',Mock()):
            rows=experiment(77,True)
        self.assertEqual(len(rows),8)
        for _,mode,phase,accuracy,settled,_ in rows:
            if mode=='aligned':
                self.assertGreater(settled,0.9)
            elif phase!='disconnect':
                self.assertLess(accuracy,0.1)
