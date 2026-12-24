"""v010: temperature test on n-gram logits x0.9 (long contexts now fire)"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['emb'][:256, 322:] *= 0.9
    for l in range(4):
        n = cfg.d_mlp if l < 3 else base
        W['L%d.w2'%l][:n] *= 0.9
