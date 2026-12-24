"""v007: induction x2: 8 more match heads in L2 (new rotations/lengths) voting into the same copy slot; readout rescaled for 16 voters"""

import numpy as np
def program(W, cfg, lib):
    rng = lib.rng(11)
    I = np.eye(32, dtype=np.float32)
    heads = [(7,4.5,6),(6,3.6,5),(5,2.7,4),(4,2.4,5),(3,1.9,6),(6,3.0,4),(5,3.5,6),(2,1.5,6)]
    s = 32**0.5
    for h,(m,tau,beta) in enumerate(heads):
        cols = slice(32*h, 32*h+31); tcol = 32*h+31
        for k in range(m):
            R = np.linalg.qr(rng.standard_normal((32,31)))[0] * np.sqrt(32/31)
            W['L2.wq'][32*k:32*k+32, cols] = s*beta*R
            W['L2.wk'][32*k+32:32*k+64, cols] = R
        W['L2.wq'][288, tcol] = s*beta*tau
        W['L2.wk'][289, tcol] = 1
        W['L2.wv'][0:32, 32*h:32*h+32] = I
        W['L2.wo'][32*h:32*h+32, 290:322] = I
    base = cfg.d_mlp - 256
    n = 188
    W['L3.b1'][base:base+n] = -2.2
    W['L3.w2'][base:base+n] *= 0.72/1.05
