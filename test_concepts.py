import unittest
from concepts import (Object, Concepts, Inference, pg, trial, panel, KEYS,
                      world, fit, image_features, response, measure, navigate)


class ConceptTests(unittest.TestCase):
    def test_pixels(self):
        law=(0,2,3,1,0,3,2,1)
        for shift in (True,False):
            item=Object(95,law,shift)
            center=image_features(item.frame())[0]
            self.assertEqual(tuple(response(center,image_features(item.frame(k))[0])
                                   for k in KEYS),law)

    def test_no_labels_or_fixed_count(self):
        model=Concepts()
        for i in range(4):
            for f in [(1,2,3),(10,9,3)]:
                model.learn(f,[i]*8)
        self.assertEqual(len(model.groups),4)

    def test_held_out(self):
        items,known,new=world(5)
        self.assertTrue({o.appearance for o in items}.isdisjoint(o.appearance for o in known+new))
        self.assertTrue({o.law for o in items}.isdisjoint(o.law for o in new))
        model=fit(items)
        for o in known:
            agent=Inference(model,[0,0,0],'active',5)
            for _ in range(2):
                k=agent.probe()
                self.assertNotIn(k,agent.observed)
                agent.observed[k]=o.law[k]
            self.assertEqual(len(agent.predict()),6)
            self.assertTrue(agent.predict().keys().isdisjoint(agent.observed))

    def test_grid_oracle(self):
        for seed in range(30):
            law=world(seed)[1][0].law
            pred={k:law[k] for k in range(2,8)}
            goal,path,used=navigate(pred,law,seed)
            needed={1 if goal[0]==4 else 3,2 if goal[1]==4 else 0}
            self.assertEqual(goal==path[-1],needed.issubset(pred.values()))
            self.assertTrue(set(used).issubset(pred))

    def test_demo(self):
        surface=pg.Surface((870,606))
        for novel in (False,True):
            data=trial(1,3,novel)
            for phase in range(11):
                panel(surface,data,phase,novel)

    def test_reproducibility(self):
        self.assertEqual(measure(2),measure(2))
