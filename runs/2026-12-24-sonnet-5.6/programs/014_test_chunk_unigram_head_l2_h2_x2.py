"""v014: test: chunk unigram head (L2 h2) x2"""

def program(W, cfg, lib):
    W['L2.wo'][64:96] *= 2.0
