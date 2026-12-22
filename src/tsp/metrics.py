"""Pixel micro counts per query; query IoU is averaged after dataset aggregation."""
import numpy as np


def counts(prediction, target, valid=None):
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.dtype != bool or target.dtype != bool or prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching boolean [Q,H,W] prediction and target arrays.')
    v = np.ones_like(target) if valid is None else np.broadcast_to(np.asarray(valid,dtype=bool),target.shape)
    axes=(1,2)
    return np.stack(((prediction&target&v).sum(axes),(prediction&~target&v).sum(axes),(~prediction&target&v).sum(axes)),axis=-1)


def summarize(total):
    total=np.asarray(total,dtype=np.int64)
    tp,fp,fn=total.T.astype(np.float64)
    div=lambda a,b:np.divide(a,b,out=np.zeros_like(a),where=b!=0)
    values={'IoU':div(tp,tp+fp+fn),'F1':div(2*tp,2*tp+fp+fn),'precision':div(tp,tp+fp),'recall':div(tp,tp+fn)}
    rows=[dict(TP=int(t[0]),FP=int(t[1]),FN=int(t[2]),**{k:float(v[i]) for k,v in values.items()}) for i,t in enumerate(total)]
    return {'per_query':rows,'query_mIoU':float(values['IoU'].mean()) if len(total) else None,
            'query_mF1':float(values['F1'].mean()) if len(total) else None,'units':'fraction [0,1]'}
