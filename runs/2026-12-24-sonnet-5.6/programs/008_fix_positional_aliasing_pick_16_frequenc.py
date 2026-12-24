"""v008: fix positional aliasing: pick 16 frequencies whose cosine sum has no large side peak over |d|<512; sharpen shift heads"""

import numpy as np
def program(W, cfg, lib):
    rng = lib.rng(5)
    d = np.arange(1, cfg.ctx)
    best, bw = 1e9, None
    for _ in range(4000):                       # pure position-code design: worst side lobe
        w = rng.uniform(0.02, np.pi, 16)
        peak = np.cos(np.outer(d, w)).sum(1).max()
        if peak < best: best, bw = peak, w
    print('worst side lobe', best)
    w = bw
    t = np.arange(cfg.ctx)[:,None]
    W['pos'][:,256:272] = np.cos(w*t)
    W['pos'][:,272:288] = np.sin(w*t)
    i = np.arange(16)
    for h in range(7):
        k = h+1
        c, s = np.cos(w*k), np.sin(w*k)
        Q = np.zeros((32,32))
        Q[i,i] = c; Q[16+i,i] = s
        Q[i,16+i] = -s; Q[16+i,16+i] = c
        W['L0.wq'][256:288, 32*h:32*h+32] = 14.0*Q
