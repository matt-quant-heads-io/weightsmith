"""v026: Extend boundary backoff repair to prose punctuation and newlines"""
def program(W, cfg, lib):
    import numpy as np
    markup=set(map(ord,"[]{}<>|=&;#'*"))
    for b in range(256):
        prose_punct=(32<=b<127 and b not in markup and not (65<=b<=90) and not (97<=b<=122) and not (48<=b<=57) and b!=32)
        if prose_punct or b in (9,10):
            W['head'][381,b]=1.0;W['head'][383,b]=0.0
    # Their custom boosts were intended for digits only; sharing the row would
    # otherwise boost punctuation too. Root digit-run odds remain intact.
    W['L5.w2'][6:8,:]=0
