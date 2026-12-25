"""v003: Build a RoPE previous-byte head and inspectable previous-byte residual features"""
def program(W, cfg, lib):
    import numpy as np
    d = cfg.d_model
    # One-hot current byte + a small constant used later as an MLP bias feature.
    E = np.zeros_like(W['emb'])
    for b in range(256):
        E[b, b] = 1.0
        E[b, 256] = 0.1
    E[256, 256] = 1.0
    W['emb'] = E
    W['head'][256, :] = 0  # constant must not alter the established bigram prior

    # Head 0: RoPE relative-position kernel peaking one byte behind the query.
    # Interleaved rotary pairs; only high-frequency pairs are used to avoid a
    # broad recency average. All token rows share q and k directions.
    W['L0.wq'].fill(0); W['L0.wk'].fill(0); W['L0.wv'].fill(0); W['L0.wo'].fill(0)
    q = np.zeros(64); k = np.zeros(64)
    for j in range(8):
        theta = 10000.0 ** (-2.0*j/64.0)
        q[2*j] = 1.0
        k[2*j] = np.cos(theta)
        k[2*j+1] = np.sin(theta)
    for b in range(256):
        W['L0.wq'][b, :64] = q
        W['L0.wk'][b, :64] = k

    # Copy the previous lowercase/uppercase/digit/space byte into 64 residual
    # features. Small amplitude leaves the direct-bigram logits almost unchanged.
    selected = [ord(c) for c in 'abcdefghijklmnopqrstuvwxyz']
    selected += [ord(c) for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ']
    selected += [ord(c) for c in '0123456789'] + [32]
    scale = np.sqrt(d/(1.01))
    for j, b in enumerate(selected):
        W['L0.wv'][b, j] = 1.0/scale
        W['L0.wo'][j, 257+j] = 0.1
    # Keep the other five heads inert.
    W['L0.w1'].fill(0); W['L0.w2'].fill(0)
