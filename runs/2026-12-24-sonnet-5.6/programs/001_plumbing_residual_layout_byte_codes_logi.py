"""v001: plumbing: residual layout, byte codes, logit subspace, sinusoidal pos, 7 shift heads in L0, unigram prior"""

import numpy as np
def program(W, cfg, lib):
    # layout: slots 0..7 (32 each) | pos 256..288 | const 288 | isbos 289 | copy 290..322 | logits 322..
    rng = lib.rng(1)
    codes = []
    while len(codes) < 256:          # +-1/sqrt(32) codes with pairwise dot <= .375
        v = rng.integers(0, 2, 32)*2.0-1
        v /= np.sqrt(32)
        if all(v@u <= 0.38 for u in codes):
            codes.append(v)
    C = np.array(codes, np.float32)
    E = W['emb']
    E[:256, 0:32] = C
    E[:, 288] = 1
    E[256, 289] = 1

    leads = [0xC2,0xC3,0xC4,0xC5,0xC9,0xCA,0xCB,0xCE,0xCF,0xD0,0xD1,0xD7,0xD8,0xD9,0xE0,0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xEB,0xEC,0xEF]
    out = [10] + list(range(32,127)) + list(range(0x80,0xC0)) + leads
    H = W['head']
    for i,b in enumerate(out):
        H[322+i, b] = 1
    other = [b for b in range(257) if b not in out]
    for b in other:
        H[322+len(out), b] = 1
    W['head_b'][other] = -6

    # unigram prior (general knowledge of English/markup frequencies, percent)
    uni = {' ':16,'e':9,'t':6.5,'a':6.5,'o':5.5,'i':5.8,'n':5.6,'s':5,'r':5,'h':3.5,'l':3.2,'d':2.8,'c':2.5,'u':2,'m':1.9,'f':1.6,'p':1.5,'g':1.5,'w':1.2,'y':1.2,'b':1,'v':.8,'k':.6,'x':.15,'j':.1,'q':.08,'z':.08,
           '\n':1.6,'[':1.3,']':1.3,',':1.0,'.':1.0,"'":.8,'|':.6,'=':.6,'&':.4,';':.5,'-':.4,':':.4,'(':.3,')':.3,'/':.4,'*':.3,'"':.2,'{':.2,'}':.2,'<':.1,'>':.1}
    p = np.full(257, 0.02)
    for c,f in uni.items(): p[ord(c)] = f
    for c in '0123456789': p[ord(c)] = .55
    for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ': p[ord(c)] = .2
    p[256] = 1e-6
    lp = np.log(p/p.sum())
    E[:256, 322:322+len(out)] = lp[out]

    # pos: [cos wt, sin wt] for 16 spread frequencies; L0 head h looks k=h+1 back
    w = np.pi*(((np.arange(1,17))*0.6180339887) % 1.0)*0.98 + 0.03
    t = np.arange(cfg.ctx)[:,None]
    W['pos'][:,256:272] = np.cos(w*t)
    W['pos'][:,272:288] = np.sin(w*t)
    I = np.eye(32, dtype=np.float32)
    for h in range(7):
        k = h+1
        c, s = np.cos(w*k), np.sin(w*k)
        cols = slice(32*h, 32*h+32)
        Q = np.zeros((32,32))
        i = np.arange(16)
        # q = [cos w(t-k), sin w(t-k)]
        Q[i,i] = c; Q[16+i,i] = s
        Q[i,16+i] = -s; Q[16+i,16+i] = c
        W['L0.wq'][256:288, cols] = 2.0*Q
        W['L0.wk'][256:288, cols] = I
        W['L0.wv'][0:32, cols] = I
        W['L0.wo'][cols, 32*k:32*k+32] = I
