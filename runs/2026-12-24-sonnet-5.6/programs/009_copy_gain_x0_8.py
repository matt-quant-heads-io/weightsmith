"""v009: copy gain x0.8"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['L3.w2'][base:base+188] *= 0.8
