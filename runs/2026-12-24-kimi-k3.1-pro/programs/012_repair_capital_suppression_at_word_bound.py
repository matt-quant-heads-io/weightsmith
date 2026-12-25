"""v012: Repair capital suppression at word boundaries and capitalized Wiki links"""
def program(W, cfg, lib):
    import numpy as np
    # Move '[' onto the shared-other head and reuse its old output row for A-Z.
    W['head'][383,ord('[')]=1.0
    W['head'][379,:]=0
    W['head'][379,65:91]=1.0
    # For boundary contexts, this exactly cancels the hierarchy's shared-other
    # contribution for capitals, leaving the root bigram's capital distribution.
    for layer in range(cfg.n_layer):
        w1=W[f'L{layer}.w1'];w2=W[f'L{layer}.w2']
        for n in range(cfg.d_mlp):
            boundary=abs(w1[32,n])>1e-8
            for st in (257,289,321):boundary=boundary or abs(w1[st+26,n])>1e-8
            if boundary:w2[n,379]=-w2[n,383]
    # Root aggregate capital odds, preserving the relative identities A-Z.
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    for a,target in [(' ',.22),('[',.30),('\n',.15),('=',.12),("'",.15)]:
        i=ord(a);old=p[i,65:91].sum();boost=np.log(target/(1-target))-np.log(old/(1-old))
        p[i,65:91]*=np.exp(boost);p[i]/=p[i].sum()
    W['head'][:256,:256]=(np.log(np.maximum(p,1e-15))/np.sqrt(384.)).astype(np.float32)
