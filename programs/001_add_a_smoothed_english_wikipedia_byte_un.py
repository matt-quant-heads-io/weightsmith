"""v001: Add a smoothed English/Wikipedia byte unigram prior on a reserved constant embedding direction; leave all block matrices untouched."""
import math
import numpy as np

def program(W, cfg, lib):
    # Rough frequencies from general English/Wikipedia knowledge, deliberately
    # smoothed.  This is a prior for optimization, not a fitted unigram model.
    p = np.full(257, 1e-5, dtype=np.float64)
    letters = {
        'e': .092, 't': .070, 'a': .065, 'o': .061, 'i': .057,
        'n': .055, 's': .052, 'r': .049, 'h': .043, 'l': .036,
        'd': .031, 'c': .027, 'u': .024, 'm': .022, 'f': .019,
        'p': .018, 'g': .017, 'w': .016, 'y': .015, 'b': .013,
        'v': .009, 'k': .007, 'x': .0025, 'j': .0015,
        'q': .0012, 'z': .0012,
    }
    # Reserve probability mass for XML, capitalization, digits and UTF-8.
    for ch, f in letters.items():
        p[ord(ch)] = .72 * f
    p[ord(' ')] = .15
    caps = {
        'A': .0025, 'B': .0015, 'C': .0020, 'D': .0012,
        'E': .0012, 'F': .0012, 'G': .0012, 'H': .0012,
        'I': .0020, 'J': .0008, 'K': .0008, 'L': .0012,
        'M': .0015, 'N': .0012, 'O': .0012, 'P': .0015,
        'Q': .0004, 'R': .0012, 'S': .0020, 'T': .0018,
        'U': .0010, 'V': .0010, 'W': .0015, 'X': .0005,
        'Y': .0007, 'Z': .0005,
    }
    for ch, f in caps.items():
        p[ord(ch)] = f
    for d in '0123456789':
        p[ord(d)] = .0015
    for d in '012':
        p[ord(d)] = .003
    punct = {
        '\n': .015, '\t': .001, '\r': .0002,
        '.': .010, ',': .010, "'": .004, '"': .004,
        '-': .006, '(': .002, ')': .002, ':': .003,
        ';': .0015, '?': .001, '!': .001, '/': .006,
        '<': .008, '>': .008, '=': .006, '[': .004,
        ']': .004, '{': .002, '}': .002, '&': .004,
        '|': .003, '*': .002, '#': .0015, '+': .001,
        '_': .0015, '%': .001, '$': .0005, '@': .0005,
        '\\': .0005, '`': .0003, '~': .0003, '^': .0002,
    }
    for ch, f in punct.items():
        p[ord(ch)] = f
    # Common UTF-8 leading/continuation bytes, with smoothing elsewhere.
    p[0xC2] = .0010
    p[0xC3] = .0015
    p[0xE2] = .0005
    for b in range(0x80, 0xC0):
        p[b] = .00008
    p[256] = 1e-12  # BOS is an input symbol, never a prediction target.
    p /= p.sum()

    # Random embeddings already provide approximately orthogonal byte codes.
    # Reserve coordinate 0 as a token-independent carrier for the prior.
    W['emb'][:, 0] = 1.0
    logp = np.log(p[:256])
    logp -= logp.mean()  # softmax-invariant centering keeps the scale moderate
    W['head'][:] = 0.0
    W['head'][0, :256] = logp.astype(np.float32)
    W['head'][0, 256] = -20.0
