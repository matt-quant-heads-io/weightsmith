"""v005: Build three previous-offset heads and a 32-way MLP logit-correction basis"""
def program(W, cfg, lib):
    import numpy as np
    d = 384
    chars = list('abcdefghijklmnopqrstuvwxyz') + [' ', '\n', '[', ']', '{', '}']
    index = {c:j for j,c in enumerate(chars)}
    # Reset layer 0 attention and use three relative-offset heads.
    for name in ('wq','wk','wv','wo'):
        W['L0.'+name].fill(0)
    for h, offset in enumerate((1,2,3)):
        q = np.zeros(64); k = np.zeros(64)
        for j in range(4):
            theta = 10000.0 ** (-2.0*j/64.0)
            q[2*j] = 1.0
            k[2*j] = np.cos(offset*theta)
            k[2*j+1] = np.sin(offset*theta)
        for b in range(256):
            W['L0.wq'][b, 64*h:64*h+64] = q
            W['L0.wk'][b, 64*h:64*h+64] = k
        start = 257 + 32*h
        width = 32 if h < 2 else 31  # reserve one dimension for an 'other' logit
        scale = np.sqrt(d/1.01)
        for j, ch in enumerate(chars[:width]):
            bs = [ord(ch)]
            if 'a' <= ch <= 'z': bs.append(ord(ch.upper()))
            for b in bs:
                W['L0.wv'][b, 64*h+j] = 1.0/scale
            W['L0.wo'][64*h+j, start+j] = 0.1

    # Output-feature basis for MLP n-gram corrections. The final dimension
    # scales every byte not individually represented, allowing exact mixtures.
    W['head'][257:, :].fill(0)
    outchars = list('abcdefghijklmnopqrstuvwxyz') + [' ', '[', ']', '{', '}']
    for j,ch in enumerate(outchars):
        W['head'][352+j, ord(ch)] = 1.0
    represented = set(map(ord,outchars))
    for b in range(256):
        if b not in represented:
            W['head'][383,b] = 1.0
    for name in ('w1','w2'): W['L0.'+name].fill(0)
