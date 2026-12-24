"""v016: opposite test: len>=5 deltas x1.2, len4 x1.05, len2 x0.93"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    f = {2:0.93, 3:1.0, 4:1.05}
    for l in range(4):
        for u in range(cfg.d_mlp if l < 3 else base):
            n = int(round(float(-W['L%d.b1'%l][u])/2 + 0.5))
            W['L%d.w2'%l][u] *= f.get(n, 1.2)
