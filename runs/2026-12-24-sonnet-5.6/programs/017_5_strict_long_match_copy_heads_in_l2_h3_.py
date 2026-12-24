"""v017: 5 strict long-match copy heads in L2 h3..h7 (m=5..7, high BOS threshold) voting into copy slot"""

import numpy as np
def program(W, cfg, lib):
    rng = lib.rng(33)
    I = np.eye(32, dtype=np.float32)
    s = 32**0.5
    for h,(m,tau,beta) in zip(range(3,8), [(7,4.6,7),(6,4.2,7),(5,3.7,7),(7,3.8,5),(4,3.1,8)]):
        cols = slice(32*h, 32*h+31); tcol = 32*h+31
        for k in range(m):
            R = np.linalg.qr(rng.standard_normal((32,31)))[0] * np.sqrt(32/31)
            W['L2.wq'][32*k:32*k+32, cols] = s*beta*R
            W['L2.wk'][32*k+32:32*k+64, cols] = R
        W['L2.wq'][288, tcol] = s*beta*tau
        W['L2.wk'][289, tcol] = 1
        W['L2.wv'][0:32, 32*h:32*h+32] = I
        W['L2.wo'][32*h:32*h+32, 290:322] = I
