from pathlib import Path
import sys
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tsp.metrics import counts,summarize
from tsp.frontend import validate_spec
from tsp.training import components,objective,parts,balanced
from tsp.pipeline import TSP,validate_evidence


class MetricTests(unittest.TestCase):
    def test_counts_and_ignore(self):
        p=np.array([[[1,1],[0,0]]],dtype=bool);g=np.array([[[1,0],[1,0]]],dtype=bool)
        np.testing.assert_array_equal(counts(p,g),[[1,1,1]])
        self.assertAlmostEqual(summarize(counts(p,g))['query_mIoU'],1/3)
        self.assertEqual(summarize(counts(p,g))['query_mF1'],.5)
        np.testing.assert_array_equal(counts(p,g,[[1,0],[1,1]]),[[1,0,1]])

    def test_aggregate_before_mean(self):
        # Per-image IoU averaging would give .5; pooled pixel IoU is .9.
        a=np.array([[9,0,0]]);b=np.array([[0,1,0]])
        self.assertEqual(summarize(a+b)['query_mIoU'],.9)

    def test_empty_foreground(self):
        self.assertEqual(summarize([[0,0,0]])['query_mIoU'],0)


class QueryTests(unittest.TestCase):
    def test_collision_rejected(self):
        with self.assertRaises(ValueError):validate_spec({'queries':[{'id':'b','sam_words':['Building'],'remote_words':['roof']}],'auxiliary':[[' building ']]})

    def test_empty_query_allowed(self):validate_spec({'queries':[],'auxiliary':[]})

    def test_duplicate_rejected(self):
        q={'id':'b','sam_words':['building'],'remote_words':['roof']}
        with self.assertRaises(ValueError):validate_spec({'queries':[q,q],'auxiliary':[['shadow']]})


class TrainingTests(unittest.TestCase):
    def test_manual_and_weak_channels_are_separate(self):
        p=torch.full((1,6,4,4),.6,requires_grad=True)
        b={'p':torch.ones(1,1,4,4),'sam':torch.ones(1,6,4,4),
           'gt':torch.ones(1,4,4,dtype=torch.bool),'manual':torch.zeros(1,4,4,4,dtype=torch.bool)}
        loss=objective(components(p,b,'SOURCE'),'SOURCE');loss.backward()
        self.assertTrue((p.grad[:,[0,1,2,5]]>0).all())
        self.assertTrue((p.grad[:,[3,4]]<0).all())

    def test_no_support_has_finite_zero_loss(self):
        p=torch.full((1,1,2,2),.5,requires_grad=True);z=torch.zeros_like(p,dtype=torch.bool)
        loss=balanced(*parts(p,z,z,z));loss.backward()
        self.assertEqual(loss.item(),0);self.assertTrue((p.grad==0).all())


@unittest.skipUnless((ROOT/'weights/verifier.pt').exists(),'Final weights installed separately')
class ModelTests(unittest.TestCase):
    def test_real_checkpoint_load_and_empty_query(self):
        torch.set_num_threads(2)
        b={'p':torch.full((1,1,512,512),.5),'x':torch.zeros(1,2,0,24,48,48),
           'sam':torch.zeros(1,0,512,512),'fa':torch.zeros(1,64,36,36),'fb':torch.zeros(1,64,36,36),
           'adapted_priors':torch.full((1,2,512,512),.5)}
        result=TSP(ROOT/'weights',device='cpu')(b)
        self.assertEqual(tuple(result['query'].shape),(0,512,512))

    def test_bad_probability_rejected(self):
        b={'p':torch.full((1,1,512,512),2.),'x':torch.zeros(1,2,0,24,48,48),
           'sam':torch.zeros(1,0,512,512),'fa':torch.zeros(1,64,36,36),'fb':torch.zeros(1,64,36,36),
           'adapted_priors':torch.full((1,2,512,512),.5)}
        with self.assertRaises(ValueError):validate_evidence(b)


if __name__=='__main__':unittest.main()
