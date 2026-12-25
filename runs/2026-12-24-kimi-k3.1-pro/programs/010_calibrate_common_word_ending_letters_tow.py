"""v010: Calibrate common word-ending letters toward their space continuation odds"""
def program(W, cfg, lib):
    import numpy as np
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    for a,target in [('e',.22),('s',.23),('d',.28),('f',.32),('y',.40),('g',.28)]:
        i,j=ord(a),32;old=p[i,j];boost=np.log(target/(1-target))-np.log(old/(1-old))
        p[i]*=np.exp(boost*(np.arange(256)==j));p[i]/=p[i].sum()
    W['head'][:256,:256]=(np.log(p)/np.sqrt(384.)).astype(np.float32)
