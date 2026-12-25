"""v014: Normalize delimiter-state values to eliminate residual-stream distortion"""
def program(W, cfg, lib):
    W['L1.wv'] *= .05
