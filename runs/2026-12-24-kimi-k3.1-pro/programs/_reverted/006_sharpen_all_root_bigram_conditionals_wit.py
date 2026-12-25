"""v006: Sharpen all root bigram conditionals with a 1.5 power transform"""
def program(W, cfg, lib):
    import numpy as np
    # Temper each hand-written bigram conditional. The original geometric
    # rankings were useful but their 0.82 decay was much too diffuse.
    z = W['head'][:256,:256].astype(np.float64)*np.sqrt(384.0)
    p = np.exp(z-z.max(axis=1,keepdims=True))
    p /= p.sum(axis=1,keepdims=True)
    beta = 1.5
    p = np.power(np.maximum(p,1e-15),beta)
    p /= p.sum(axis=1,keepdims=True)
    W['head'][:256,:256] = (np.log(p)/np.sqrt(384.0)).astype(np.float32)
