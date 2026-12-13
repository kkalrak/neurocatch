import unittest
from unittest.mock import Mock,patch
from meta import Tracker, Memory, play, lab, g


class MetaTests(unittest.TestCase):
    def test_isolated_outlier(self):
        t=Tracker('recall')
        for _ in range(12):
            t.update(6)
        self.assertEqual(t.update(-6),6)
        self.assertEqual(t.alpha,0.)
        t.update(6)
        self.assertFalse(t.pending)
        self.assertEqual(t.switches,0)

    def test_recall_uses_previous_estimate(self):
        for mode,expected in [('recall',6),('gate_only',6.5)]:
            t=Tracker(mode)
            for x in [6]*12+[-6]*12+[6.5,6.5]:
                t.update(x)
            self.assertEqual(t.active.mu,expected)
            self.assertEqual(t.switches,2)
            self.assertEqual(t.reuses,int(mode=='recall'))

    def test_expiration(self):
        t=Tracker('recall')
        for x in [6]*12+[-6]*360:
            t.update(x)
        self.assertFalse(t.archive)
        self.assertEqual(t.expired,1)

    def test_rate(self):
        t=Tracker('adaptive')
        for x in [6]*30:
            t.update(x)
        prior=t.alpha
        for x in [5,7]*20:
            t.update(x)
        self.assertLess(t.alpha,prior)

    def test_no_future_leakage(self):
        for mode in ('adaptive','recall'):
            rows=lab(29,mode)
            self.assertEqual(rows[0][3:5],lab(29,'adaptive')[0][3:5])

    def test_live(self):
        with patch.object(g,'clock',Mock()):
            row,stopped=play(1400,'recall',Memory(),True)
        self.assertFalse(stopped)
        self.assertEqual(row[8],1)
        self.assertGreater(row[5],.8)
