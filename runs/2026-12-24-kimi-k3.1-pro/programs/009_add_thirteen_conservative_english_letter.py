"""v009: Add thirteen conservative English letter-bigram odds corrections"""
def program(W, cfg, lib):
    import numpy as np
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    specs=[('a','n',.20),('o','n',.20),('r','e',.22),('m','e',.22),('c','o',.20),('c','e',.13),('l','i',.13),('n','d',.13),('w','a',.15),('w','e',.14),('b','e',.18),('p','e',.13),('k','e',.18)]
    for a,b,target in specs:
        i,j=ord(a),ord(b);old=p[i,j];boost=np.log(target/(1-target))-np.log(old/(1-old))
        p[i]*=np.exp(boost*(np.arange(256)==j));p[i]/=p[i].sum()
    W['head'][:256,:256]=(np.log(p)/np.sqrt(384.)).astype(np.float32)
