"""v019: Repair digit boundaries and add numeric comma and decimal group-odds circuits"""
def program(W, cfg, lib):
    import numpy as np
    # Move '{' to shared-other and reuse its old row for the digit group.
    W['head'][383,ord('{')]=1.0;W['head'][383,48:58]=0.0
    W['head'][381,:]=0;W['head'][381,48:58]=1.0
    # Cancel digit suppression in space-containing n-gram contexts.
    for layer in range(cfg.n_layer):
        w1=W[f'L{layer}.w1'];w2=W[f'L{layer}.w2']
        for n in range(cfg.d_mlp):
            boundary=abs(w1[32,n])>1e-8
            for st in (257,289,321):boundary=boundary or abs(w1[st+26,n])>1e-8
            if boundary:w2[n,381]=0.0
    # Digit previous-byte code on the otherwise unused newline feature 27.
    for h in range(3):
        W['L0.wv'][10,64*h+27]=0
        for b in range(48,58):W['L0.wv'][b,64*h+27]=1/np.sqrt(384/1.01)
    # Numeric comma/decimal corrections in two spare late neurons.
    for n,current,target in [(6,',',.55),(7,'.',.40)]:
        W['L5.w1'][:,n]=0;W['L5.w2'][n,:]=0
        W['L5.w1'][ord(current),n]=1/19.35;W['L5.w1'][257+27,n]=1/1.22;W['L5.w1'][256,n]=-1.5/1.935
        z=W['head'][ord(current),:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max());p/=p.sum()
        old=p[48:58].sum();boost=np.log(target/(1-target))-np.log(old/(1-old))
        W['L5.w2'][n,381]=np.clip(boost,-6,6)*(4*np.sqrt(1.03)/np.sqrt(384.))
    # Root aggregate digit odds at likely number starts.
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    for a,target in [(' ',.025),('[',.04),('(',.10)]:
        i=ord(a);old=p[i,48:58].sum();boost=np.log(target/(1-target))-np.log(old/(1-old));p[i,48:58]*=np.exp(boost);p[i]/=p[i].sum()
    W['head'][:256,:256]=(np.log(np.maximum(p,1e-15))/np.sqrt(384.)).astype(np.float32)
