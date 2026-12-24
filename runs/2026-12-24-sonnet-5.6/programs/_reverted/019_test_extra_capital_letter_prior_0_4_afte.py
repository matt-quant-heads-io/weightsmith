"""v019: test: extra capital-letter prior (+0.4) after space, [ and |"""

def program(W, cfg, lib):
    # output dims: 322 = newline, then printable ASCII 32..126 at 323..417
    E = W['emb']
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        for p in " [|":
            E[ord(p), 323 + ord(c) - 32] += 0.4
