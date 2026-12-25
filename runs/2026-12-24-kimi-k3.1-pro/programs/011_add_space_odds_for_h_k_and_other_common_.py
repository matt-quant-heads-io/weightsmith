"""v011: Add space odds for h, k, and other common word-final letters"""
def program(W, cfg, lib):
    import numpy as np
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    for a,target in [('t',.20),('n',.20),('m',.20),('a',.08),('u',.10),('h',.12),('k',.22),('w',.20)]:
        i,j=ord(a),32;old=p[i,j];boost=np.log(target/(1-target))-np.log(old/(1-old))
        p[i]*=np.exp(boost*(np.arange(256)==j));p[i]/=p[i].sum()
    W['head'][:256,:256]=(np.log(p)/np.sqrt(384.)).astype(np.float32)
