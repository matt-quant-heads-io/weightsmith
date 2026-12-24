"""v019: saturate copy boost above 7 votes (68 spare neurons, negative output), and allow higher slope below"""

import numpy as np
def program(W, cfg, lib):
    leads = [0xC2,0xC3,0xC4,0xC5,0xC9,0xCA,0xCB,0xCE,0xCF,0xD0,0xD1,0xD7,0xD8,0xD9,0xE0,0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xEB,0xEC,0xEF]
    out = [10] + list(range(32,127)) + list(range(0x80,0xC0)) + leads
    idx = {b:i for i,b in enumerate(out)}
    C = W['emb'][:256, 0:32]
    base = cfg.d_mlp - 256
    W['L3.w2'][base:base+188] *= 1.3
    slope = float(W['L3.w2'][base+idx[ord('e')], 322+idx[ord('e')]])
    extra = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ]|.,-"[:68]
    for j,ch in enumerate(extra):
        u = base + 188 + j
        W['L3.w1'][:, u] = 0
        W['L3.w1'][290:322, u] = C[ord(ch)]
        W['L3.b1'][u] = -8.0
        W['L3.w2'][u] = 0
        W['L3.w2'][u, 322+idx[ord(ch)]] = -0.7*slope
