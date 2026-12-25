"""v002: Add a smoothed hand-written English and Wiki byte-bigram table"""
def program(W, cfg, lib):
    import numpy as np
    # Recover the previous program's byte prior (not a corpus statistic).
    z = W['head'][0, :256].astype(np.float64) * np.sqrt(384.0)
    base = np.exp(z - z.max()); base /= base.sum()

    # Successors are listed in rough decreasing order from English orthography.
    # Geometric weights are only a convenient way to express those rankings.
    seq = {
      'a': "nrltsmdcigbe ypuvawkzfxoqjh",
      'b': "e r aoluiybsjtdnm",
      'c': "oaehritulk cyspnd",
      'd': " eiaourysdlgtncm",
      'e': " rnsdatlcmexipouyvefbg",
      'f': " efoairulftys",
      'g': " eaoirhnlugsytdm",
      'h': "eaiourtynlsmhw",
      'i': "nstocareldmfvgzbpuxikh",
      'j': "uoeai",
      'k': "esinaolyt uhr",
      'l': " eliayosdtufnmvkbcp",
      'm': " eaiospbumynlct",
      'n': " gtdeascionklyruhfm",
      'o': "n rftuslmcpoawdivgkey",
      'p': " earolistuphnym",
      'q': "u",
      'r': " eaiostndyruc lm gkpb",
      's': " tesiouhcpnlykmaweb",
      't': " heioartsyulncwmg",
      'u': "rstlnceadimpg obskf",
      'v': "eiaosyr",
      'w': " aeionhsrldytu",
      'x': " ptieacuos",
      'y': " seoailntrpmd",
      'z': " eaiozysul"
    }
    cond = np.tile(base[None, :], (256, 1)).astype(np.float64)

    def distribution(chars, decay=.82):
        q = np.zeros(256, dtype=np.float64)
        seen = set(); chars = [c for c in chars if not (c in seen or seen.add(c))]
        for rank, ch in enumerate(chars):
            q[ord(ch)] = decay ** rank
        q /= q.sum()
        return q

    def mix(prev, q, amount):
        cond[ord(prev)] = (1-amount)*base + amount*q

    for ch, chars in seq.items():
        mix(ch, distribution(chars), .86)
        # Capitals usually occur at a word's beginning, so a following space
        # is much less likely than after the corresponding lowercase letter.
        chars2 = chars.replace(' ', '') + ' ' + ch.upper()
        mix(ch.upper(), distribution(chars2, .84), .88)

    # Word starts after horizontal whitespace.
    starts = "taoiwsc bpmhfr ednglu"
    starts = starts.replace(' ', '') + "vjkyxqz"
    q = distribution(starts, .91)
    # Add a realistic mass of capitals and markup at word boundaries.
    q *= .79
    for ch in "TAIWSBCPHMFREONDGL":
        q[ord(ch)] += .006
    for ch in "['<{*-":
        q[ord(ch)] += .004
    q /= q.sum()
    mix(' ', q, .92)
    mix('\t', q, .75)

    # Line starts in Wikipedia often begin headings, lists, tables or links.
    qline = distribution(" =*[{:;|}<_-'#", .88)
    qline += .65*q
    qline /= qline.sum()
    mix('\n', qline, .88)

    # Digits tend to occur in runs (years, dates and numbers).
    qd = np.zeros(256)
    for ch in '0123456789': qd[ord(ch)] = 1
    for ch, val in {'.':5, ',':2, '-':1, ' ':5, ']':1, ')':1, ':':1}.items():
        qd[ord(ch)] = val
    qd /= qd.sum()
    for ch in '0123456789': mix(ch, qd, .82)

    # Explicit punctuation and markup continuations.
    special = {
      '[': '[abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ{',
      ']': '] .,\n():;|}',
      '{': '{|abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ#',
      '}': '} .\n,|;]',
      '<': '/!abcdefghijklmnop qrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ',
      '>': ' \n abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ[',
      '|': ' }abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\n',
      '=': '= "\'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ',
      '&': 'lagq#n',
      ';': ' \nabcdefghijklmnopqrstuvwxyz',
      '#': 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
      "'": "' abcdefghijklmnopqrstuvwxyz.,!?",
      '*': " *'\nabcdefghijklmnopqrstuvwxyz",
      '.': ' 0123456789\n,)]}abcdefghijklmnopqrstuvwxyz',
      ',': ' 0123456789\nabcdefghijklmnopqrstuvwxyz',
      '-': '- abcdefghijklmnopqrstuvwxyz0123456789>',
      '(': 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789[',
      ')': ' .,\n;:]}',
      ':': ' :*\nabcdefghijklmnopqrstuvwxyz0123456789',
      '/': '>abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ*',
      '"': ' abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,>',
      '!': '!- abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ',
      '?': ' \n"abcdefghijklmnopqrstuvwxyz',
      '_': 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'
    }
    for ch, chars in special.items():
        mix(ch, distribution(chars, .82), .86)

    # UTF-8 syntax is nearly deterministic at the byte level.
    for lead in range(0xC2, 0xF0):
        q = np.zeros(256)
        lo, hi = (0x80, 0xC0)
        if lead == 0xE0: lo = 0xA0
        if lead == 0xED: hi = 0xA0
        if lead == 0xF0: lo = 0x90
        q[lo:hi] = 1.0
        q /= q.sum()
        cond[lead] = .02*base + .98*q
    # Continuation bytes return to the general prior; a second continuation is
    # also possible after three/four-byte leads, but the prior backoff covers it.

    cond = np.maximum(cond, 1e-12)
    cond /= cond.sum(axis=1, keepdims=True)
    logits = np.full((257, 257), -20.0, dtype=np.float64)
    logits[:256, :256] = np.log(cond)
    logits[256, :256] = np.log(base)
    W['head'][:257, :] = (logits / np.sqrt(384.0)).astype(np.float32)
