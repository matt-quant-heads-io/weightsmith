"""v004: Sharpen previous-byte attention using four high-frequency RoPE pairs"""
def program(W, cfg, lib):
    import numpy as np
    # Sharpen the existing previous-byte kernel. Four highest rotary frequencies
    # give a larger previous-vs-self logit gap while their incommensurate periods
    # suppress distant periodic aliases.
    q = np.zeros(64); k = np.zeros(64)
    for j in range(4):
        theta = 10000.0 ** (-2.0*j/64.0)
        q[2*j] = 1.0
        k[2*j] = np.cos(theta)
        k[2*j+1] = np.sin(theta)
    for b in range(256):
        W['L0.wq'][b, :64] = q
        W['L0.wk'][b, :64] = k
