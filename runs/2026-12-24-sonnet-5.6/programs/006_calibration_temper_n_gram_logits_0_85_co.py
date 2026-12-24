"""v006: calibration: temper n-gram logits 0.85, copy gain 1.3->1.05, capitals after space/[/|/newline, punctuation after letters"""

import numpy as np
def program(W, cfg, lib):
    leads = [0xC2,0xC3,0xC4,0xC5,0xC9,0xCA,0xCB,0xCE,0xCF,0xD0,0xD1,0xD7,0xD8,0xD9,0xE0,0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xEB,0xEC,0xEF]
    out = [10] + list(range(32,127)) + list(range(0x80,0xC0)) + leads
    idx = {b:i for i,b in enumerate(out)}
    g = 0.85
    base = cfg.d_mlp - 256
    W['emb'][:256, 322:] *= g
    for l in range(4):
        n = cfg.d_mlp if l < 3 else base      # leave the copy readout alone
        W['L%d.w2'%l][:n] *= g
    for i in range(len(out)):
        W['L3.w2'][base+i] *= 1.05/1.3
    E = W['emb']
    # initials of capitalised words (names, places, sentence starts), from general knowledge
    caps = dict(zip("TASCMBIPRHDEFGLNWJKOUVYQXZ",
                    [1.5,1.3,1.2,1.1,1.0,1.0,.9,.8,.6,.6,.6,.5,.5,.5,.5,.5,.5,.6,.2,.2,.2,.1,0,-1,-1.2,-.8]))
    for ctx, amt in ((' ',1.1), ('[',0.9), ('|',0.8), ('\n',0.5), ('(',0.6), ('"',0.4)):
        for c, s in caps.items():
            E[ord(ctx), 322+idx[ord(c)]] += amt + 0.6*(s - 0.7)
    for c in range(ord('a'), ord('z')+1):
        for p, amt in ((',',0.7), ('.',0.7), (']',0.4), ('|',0.3), (')',0.4), ("'",0.3), ('-',0.3)):
            E[c, 322+idx[ord(p)]] += amt
