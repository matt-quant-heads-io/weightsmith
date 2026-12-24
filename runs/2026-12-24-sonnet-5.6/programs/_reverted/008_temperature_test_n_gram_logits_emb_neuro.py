"""v008: temperature test: n-gram logits (emb + neurons) x0.85 again"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['emb'][:256, 322:] *= 0.85
    for l in range(4):
        n = cfg.d_mlp if l < 3 else base
        W['L%d.w2'%l][:n] *= 0.85
