"""v019: test: stronger copy gain for capitals (x1.4), where n-grams are weakest"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['L3.w2'][base+34 : base+60] *= 1.4
