"""v011: local adaptivity: L2 heads for in-chunk bigram (m=1), trigram (m=2) and unigram (uniform attention), written linearly into logits"""

import numpy as np
def program(W, cfg, lib):
    rng = lib.rng(21)
    leads = [0xC2,0xC3,0xC4,0xC5,0xC9,0xCA,0xCB,0xCE,0xCF,0xD0,0xD1,0xD7,0xD8,0xD9,0xE0,0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xEB,0xEC,0xEF]
    out = [10] + list(range(32,127)) + list(range(0x80,0xC0)) + leads
    C = W['emb'][:256, 0:32]
    M = C[out].T                                  # 32 x 187 matched filter: code -> byte logits
    I = np.eye(32, dtype=np.float32)
    s = 32**0.5
    for h,(m,tau,beta,alpha) in enumerate([(1,0.3,8,2.0), (2,1.2,7,2.0), (0,0,0,1.5)]):
        cols = slice(32*h, 32*h+31); tcol = 32*h+31
        for k in range(m):
            R = np.linalg.qr(rng.standard_normal((32,31)))[0] * np.sqrt(32/31)
            W['L2.wq'][32*k:32*k+32, cols] = s*beta*R
            W['L2.wk'][32*k+32:32*k+64, cols] = R
        if m:
            W['L2.wq'][288, tcol] = s*beta*tau
            W['L2.wk'][289, tcol] = 1
        W['L2.wv'][0:32, 32*h:32*h+32] = I
        W['L2.wo'][32*h:32*h+32, 322:322+len(out)] = alpha*M
