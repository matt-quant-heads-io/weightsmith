"""v008: Correct six high-confidence English bigram odds while preserving alternative ratios"""
def program(W, cfg, lib):
    import numpy as np
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    specs=[('t','h',.30),('h','e',.38),('i','n',.28),('v','e',.55),('q','u',.95),('j','u',.40)]
    for a,b,target in specs:
        i,j=ord(a),ord(b);old=p[i,j];boost=np.log(target/(1-target))-np.log(old/(1-old))
        p[i]*=np.exp(boost*(np.arange(256)==j));p[i]/=p[i].sum()
    W['head'][:256,:256]=(np.log(p)/np.sqrt(384.)).astype(np.float32)
