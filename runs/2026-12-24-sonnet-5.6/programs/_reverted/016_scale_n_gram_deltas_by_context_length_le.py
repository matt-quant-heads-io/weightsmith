"""v016: scale n-gram deltas by context length: len2 x1.1, len3 x1.0, len4 x0.95, len>=5 x0.8"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    f = {2:1.1, 3:1.0, 4:0.95}
    for l in range(4):
        for u in range(cfg.d_mlp if l < 3 else base):
            n = int(round(float(-W['L%d.b1'%l][u])/2 + 0.5))
            W['L%d.w2'%l][u] *= f.get(n, 0.8)
