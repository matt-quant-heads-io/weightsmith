"""v017: Treat BOS as a negative boundary value to prevent chunk-start self n-grams"""
def program(W, cfg, lib):
    import numpy as np
    for h in range(3):
        W['L0.wk'][256,64*h:64*h+64]=W['L0.wk'][97,64*h:64*h+64]
        W['L0.wv'][256,64*h:64*h+32]=-1/np.sqrt(384/1.01)
