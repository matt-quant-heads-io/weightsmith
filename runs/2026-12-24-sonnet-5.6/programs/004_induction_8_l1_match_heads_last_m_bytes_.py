"""v004: induction: 8 L1 match heads (last m bytes, BOS fallback) vote into copy slot; L3 threshold neurons turn votes into logits"""

import numpy as np
def program(W, cfg, lib):
    rng = lib.rng(7)
    leads = [0xC2,0xC3,0xC4,0xC5,0xC9,0xCA,0xCB,0xCE,0xCF,0xD0,0xD1,0xD7,0xD8,0xD9,0xE0,0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xEB,0xEC,0xEF]
    out = [10] + list(range(32,127)) + list(range(0x80,0xC0)) + leads
    I = np.eye(32, dtype=np.float32)
    # (match length m, BOS threshold in matched-byte units, sharpness beta)
    heads = [(7,3.6,4),(5,3.1,4),(4,2.8,4),(3,2.3,5),(7,3.6,4),(5,3.1,4),(4,2.8,3),(2,1.7,6)]
    for h,(m,tau,beta) in enumerate(heads):
        cols = slice(32*h, 32*h+31); tcol = 32*h+31
        for k in range(m):
            R = np.linalg.qr(rng.standard_normal((32,31)))[0] * np.sqrt(32/31)   # random rotation for offset k
            W['L1.wq'][32*k:32*k+32, cols] = beta*R          # query: c_t, c_t-1, ...
            W['L1.wk'][32*k+32:32*k+64, cols] = R            # key:   c_s-1, c_s-2, ...
        W['L1.wq'][288, tcol] = beta*tau                     # BOS scores tau
        W['L1.wk'][289, tcol] = 1
        W['L1.wv'][0:32, 32*h:32*h+32] = I                   # value: the byte at s
        W['L1.wo'][32*h:32*h+32, 290:322] = I
    # readout: one neuron per byte, relu(votes - theta)
    C = W['emb'][:256, 0:32]
    base = cfg.d_mlp - 256
    for i,b in enumerate(out):
        u = base + i
        W['L3.w1'][:, u] = 0
        W['L3.w1'][290:322, u] = C[b]
        W['L3.b1'][u] = -1.3
        W['L3.w2'][u] = 0
        W['L3.w2'][u, 322+i] = 1.3
