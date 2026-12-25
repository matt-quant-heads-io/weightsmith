"""v001: Build an exact byte unigram prior with one-hot embeddings and disable random blocks"""
def program(W, cfg, lib):
    import numpy as np
    # Disable all random blocks: this program builds a pure output prior.
    for i in range(cfg.n_layer):
        for name in ('wq', 'wk', 'wv', 'wo', 'w1', 'w2'):
            W[f'L{i}.{name}'].fill(0)

    # One-hot byte embeddings. RMSNorm multiplies a one-hot row by sqrt(d_model).
    W['emb'].fill(0)
    for b in range(257):
        W['emb'][b, b] = 1.0

    # A broad English/Wikipedia byte prior, assigned from general language
    # knowledge rather than corpus measurements. Rare bytes retain a floor.
    p = np.full(256, 2e-6, dtype=np.float64)
    lower = {
        'e':12.7,'t':9.1,'a':8.2,'o':7.5,'i':7.0,'n':6.7,'s':6.3,
        'h':6.1,'r':6.0,'d':4.3,'l':4.0,'c':2.8,'u':2.8,'m':2.4,
        'w':2.4,'f':2.2,'g':2.0,'y':2.0,'p':1.9,'b':1.5,'v':0.98,
        'k':0.77,'j':0.15,'x':0.15,'q':0.095,'z':0.074
    }
    total = sum(lower.values())
    for ch, f in lower.items():
        p[ord(ch)] = 0.69 * f / total
    # Capitals are much rarer and concentrated at sentence/name starts.
    for ch, f in lower.items():
        p[ord(ch.upper())] = 0.038 * f / total
    p[32] = 0.146
    p[10] = 0.009
    p[9] = 0.0005
    for ch in '0123456789':
        p[ord(ch)] = 0.0019
    # Common wiki/XML punctuation.
    marks = {
        '[':.009, ']':.009, '{':.003, '}':.003, '<':.006, '>':.006,
        '|':.007, '=':.006, '&':.003, ';':.003, '#':.002,
        "'":.005, '*':.002,
        '.':.006, ',':.006, '-':.003, '(':.002, ')':.002,
        '"':.0015, ':':.0015, '/':.0015, '!':.0004, '?':.0004,
        '%':.0003, '+':.0003, '_':.0005, '$':.0001, '@':.0001,
        '\\':.0001, '^':.00005, '`':.00005, '~':.00005
    }
    for ch, v in marks.items():
        p[ord(ch)] = v
    # UTF-8 lead and continuation bytes, plus a small spread over the rest.
    for b in range(128, 256):
        p[b] = 0.000012
    for b in range(0x80, 0xC0):
        p[b] = 0.000035
    p[0xC2] = 0.0007
    p[0xC3] = 0.0007
    for b in range(0xC4, 0xF0):
        p[b] = 0.00004
    p /= p.sum()
    logits = np.full(257, -20.0)
    logits[:256] = np.log(p)
    H = np.zeros((384, 257), dtype=np.float32)
    H[:257, :] = (logits / np.sqrt(384.0))[None, :]
    W['head'] = H
