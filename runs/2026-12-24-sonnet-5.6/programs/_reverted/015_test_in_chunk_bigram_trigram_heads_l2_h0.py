"""v015: test: in-chunk bigram/trigram heads (L2 h0,h1) x1.7"""

def program(W, cfg, lib):
    W['L2.wo'][0:64] *= 1.7
