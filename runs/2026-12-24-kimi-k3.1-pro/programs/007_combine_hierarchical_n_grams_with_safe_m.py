"""v007: Combine hierarchical n-grams with safe markup, punctuation, and digit odds corrections"""
def program(W, cfg, lib):
    import numpy as np
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    specs=[('[','[',.45),(']',']',.42),('{','{',.45),('}','}',.45),('<','/',.32),("'", "'",.28),('=','=',.24),('.', ' ',.55),(',', ' ',.72),(')',' ',.34)]
    for a,b,target in specs:
        i,j=ord(a),ord(b);old=p[i,j];boost=np.log(target/(1-target))-np.log(old/(1-old))
        p[i]*=np.exp(boost*(np.arange(256)==j));p[i]/=p[i].sum()
    for a in '0123456789':
        i=ord(a);old=p[i,48:58].sum();target=.50;boost=np.log(target/(1-target))-np.log(old/(1-old))
        p[i,48:58]*=np.exp(boost);p[i]/=p[i].sum()
    W['head'][:256,:256]=(np.log(np.maximum(p,1e-15))/np.sqrt(384.)).astype(np.float32)
