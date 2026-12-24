"""v020: test: copy gain lowercase x0.85"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['L3.w2'][base+66 : base+92] *= 0.85
