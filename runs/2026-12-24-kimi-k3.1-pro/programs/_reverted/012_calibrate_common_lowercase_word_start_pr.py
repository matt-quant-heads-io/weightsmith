"""v012: Calibrate common lowercase word-start probabilities after spaces"""
def program(W, cfg, lib):
    import numpy as np
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    for b,target in [('t',.11),('a',.10),('i',.075),('s',.065),('o',.060),('w',.055)]:
        i,j=32,ord(b);old=p[i,j];boost=np.log(target/(1-target))-np.log(old/(1-old))
        p[i]*=np.exp(boost*(np.arange(256)==j));p[i]/=p[i].sum()
    W['head'][:256,:256]=(np.log(p)/np.sqrt(384.)).astype(np.float32)
