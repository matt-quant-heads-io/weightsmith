"""v007: induction readout: higher threshold (1.3->2.0), slightly lower gain (1.05->0.9)"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['L3.b1'][base:base+188] = -2.0
    W['L3.w2'][base:base+188] *= 0.9/1.05
