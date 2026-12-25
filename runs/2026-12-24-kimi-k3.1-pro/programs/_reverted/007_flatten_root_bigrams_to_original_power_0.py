"""v007: Flatten root bigrams to original power 0.75 after sharpening regressed"""
def program(W, cfg, lib):
    import numpy as np
    # Current rows are original^1.5; another 0.5 power gives original^0.75.
    z = W['head'][:256,:256].astype(np.float64)*np.sqrt(384.0)
    p = np.exp(z-z.max(axis=1,keepdims=True)); p /= p.sum(axis=1,keepdims=True)
    p = np.sqrt(p); p /= p.sum(axis=1,keepdims=True)
    W['head'][:256,:256] = (np.log(p)/np.sqrt(384.0)).astype(np.float32)
