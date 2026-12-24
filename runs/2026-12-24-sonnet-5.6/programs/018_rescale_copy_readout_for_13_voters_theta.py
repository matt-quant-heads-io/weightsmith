"""v018: rescale copy readout for 13 voters: theta 4, gain x0.6"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['L3.b1'][base:base+188] = -4.0
    W['L3.w2'][base:base+188] *= 0.6
