"""Frozen target experts using the attributed Seg2Change CACH head."""
import torch
from torch import nn
import torch.nn.functional as F

class NativeDecoder(nn.Module):
    def __init__(self,head):
        super().__init__();self.head=head
        self.head.requires_grad_(True)
        self.head.adapterA.requires_grad_(False);self.head.adapterB.requires_grad_(False)

    def forward(self,b):
        h=self.head
        a=[layer(v.float()) for layer,v in zip(h.resize_layers,b['a'])]
        c=[layer(v.float()) for layer,v in zip(h.resize_layers,b['b'])]
        differences=[layer(x,y) for layer,x,y in zip((h.diff_fdr0,h.diff_fdr1,h.diff_fdr2,h.diff_fdr3),a,c)]
        refined=[layer(d,x,y) for layer,d,x,y in zip((h.aggregator0,h.aggregator1,h.aggregator2,h.aggregator3),differences,a,c)]
        output,p1,p2,p3=h.upsampler(*refined,get_multi=True)
        oa=h.upsampler(*a,get_multi=False);ob=h.upsampler(*c,get_multi=False)
        values=[h.class_embed(output),h.class_embed1(p1),h.class_embed2(p2),h.class_embed3(p3),h.class_embedA(oa),h.class_embedB(ob)]
        return tuple(F.interpolate(v,(504,504),mode='bilinear',align_corners=False) for v in values)


def native_outputs(outputs,size):
    return tuple(F.interpolate(v.float(),size,mode='bilinear',align_corners=True) for v in outputs)
