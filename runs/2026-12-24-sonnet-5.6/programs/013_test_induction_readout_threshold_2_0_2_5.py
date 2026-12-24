"""v013: test: induction readout threshold 2.0 -> 2.5"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['L3.b1'][base:base+188] = -2.5
