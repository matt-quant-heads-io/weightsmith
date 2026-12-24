"""v014: test: another x0.92 temperature on n-gram logits"""

def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    W['emb'][:256, 322:] *= 0.92
    for l in range(4):
        n = cfg.d_mlp if l < 3 else base
        W['L%d.w2'%l][:n] *= 0.92
