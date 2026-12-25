"""v002: Add explicit byte-identity features and a moderate, editable English/Wikitext bigram association prior while retaining 126 random embedding channels."""
import math
import numpy as np

def program(W, cfg, lib):
    # Coordinates: 0 = constant/unigram, 1..256 = byte identity,
    # 257 = BOS identity, 258..383 = original random features.
    W['emb'][:, 1:258] = 0.0
    for b in range(256):
        W['emb'][b, b + 1] = 1.0
    W['emb'][256, 257] = 1.0

    # Every row now has squared norm 128, hence RMSNorm multiplies by sqrt(3).
    # Preserve the effective unigram logits from v001 under that rescaling.
    rt3 = math.sqrt(3.0)
    W['head'][0, :] /= rt3
    W['head'][0, 256] = -20.0
    W['head'][1:258, :] = 0.0

    A = {}

    def assoc(src, dst, weight):
        A.setdefault(ord(src), {})[ord(dst)] = weight

    def many(src, dsts, weight):
        for d in dsts:
            assoc(src, d, weight)

    # Word boundaries and capitalization after whitespace/punctuation.
    many(' ', 'taoiwcsbpmfh', 1.2)
    many(' ', 'derlgnuvjk', 0.5)
    for b in range(ord('A'), ord('Z') + 1):
        A.setdefault(ord(' '), {})[b] = 1.4
        A.setdefault(ord('\n'), {})[b] = 1.0
        # Capitals are usually followed by lowercase in ordinary prose.
        for d in range(ord('a'), ord('z') + 1):
            A.setdefault(b, {})[d] = 0.8
    many(' ', '[[<', 0.6)
    many('\n', ' =*[{:|-<!', 1.2)
    for s in '.?':
        assoc(s, ' ', 4.0)
        assoc(s, '\n', 1.0)
    assoc('!', ' ', 4.0)
    assoc(',', ' ', 4.0)
    assoc(';', ' ', 3.0)
    assoc(':', ' ', 2.0)
    assoc(')', ' ', 1.0)
    assoc(')', '.', 1.0)

    # Common English conditional letter structure (additive log odds).
    digraphs = {
        't': {'h': 2.2, 'o': 1.2, 'i': .7, 'e': .7, 'a': .5, ' ': .3},
        'e': {' ': .8, 'r': 1.0, 's': .8, 'n': .7, 'd': .7, 'a': .4, 't': .4},
        'a': {'n': 1.5, 't': 1.0, 'l': .9, 's': .7, 'r': .7, ' ': .5, 'i': .4},
        'o': {'f': 1.8, 'n': 1.0, 'r': .9, 'u': .7, 'm': .5, 't': .4, ' ': .5},
        'i': {'n': 2.0, 't': 1.0, 's': .9, 'o': .7, 'c': .7, 'e': .5, 'a': .4, 'l': .4},
        'n': {' ': .8, 'd': 1.0, 'g': .9, 't': .8, 'e': .6, 's': .5, 'a': .4},
        's': {' ': .8, 't': 1.2, 'e': .8, 's': .5, 'a': .5, 'i': .5, 'o': .4},
        'r': {'e': 1.5, 's': .6, 'a': .6, 'o': .6, 'i': .5, ' ': .5},
        'h': {'e': 2.2, 'a': 1.2, 'i': .9, 'o': .6, ' ': .3},
        'l': {' ': .5, 'l': .8, 'e': .9, 'i': .7, 'a': .6, 'y': .5, 'o': .4},
        'd': {' ': .8, 'e': .7, 'a': .5, 'i': .5, 'o': .4, 's': .4},
        'c': {'o': 1.3, 'a': 1.0, 'e': .9, 't': .8, 'i': .6, 'h': .6, 'k': .5},
        'u': {' ': .5, 'r': .8, 's': .7, 't': .6, 'l': .5, 'n': .5, 'e': .4},
        'm': {' ': .5, 'e': .9, 'a': .7, 'p': .7, 'i': .6, 'o': .5, 's': .4},
        'f': {' ': .6, 'o': 1.2, 'a': .8, 'i': .7, 'e': .6, 'r': .5},
        'p': {' ': .4, 'a': .9, 'e': .8, 'r': .8, 'o': .7, 'l': .6, 'i': .5},
        'g': {' ': .5, 'e': .9, 'a': .7, 'o': .5, 'i': .5, 's': .4},
        'w': {' ': .4, 'a': 1.0, 'i': .9, 'e': .8, 'o': .6, 'h': .5},
        'y': {' ': .8, 'o': .8, 'e': .5, 'a': .4, 's': .4},
        'b': {' ': .4, 'e': 1.0, 'a': .7, 'o': .6, 'l': .5, 'i': .5, 'u': .4},
        'v': {'e': 1.5, 'a': .8, 'i': .7, 'o': .6},
        'k': {' ': .5, 'e': .9, 'i': .7, 'n': .6, 'a': .5, 's': .4},
        'x': {' ': .5, 't': .8, 'p': .7, 'e': .6, 'i': .5, 'a': .4},
        'j': {' ': .4, 'a': .8, 'o': .8, 'u': .7, 'e': .6},
        'q': {'u': 6.0},
        'z': {' ': .5, 'e': .8, 'a': .6, 'i': .5, 'o': .4},
    }
    for s, row in digraphs.items():
        for d, v in row.items():
            assoc(s, d, v)

    # High-confidence Wiki/XML syntax pairs.
    for s, d in [('[', '['), (']', ']'), ('{', '{'), ('}', '}')]:
        assoc(s, d, 4.0)
    many('<', '/!ptnrcuimsbfh', 2.2)
    many('&', 'algqn#', 2.8)
    assoc('=', '=', 1.2)
    assoc('=', ' ', 1.0)
    many('|', ' }|-', 1.0)
    many('*', '* ', 1.2)
    assoc('-', '-', 1.0)
    assoc('/', '>', 2.0)

    # Runs of digits (years, dates, numbers) and UTF-8 continuation bytes.
    for s in '0123456789':
        many(s, '0123456789', 1.8)
        many(s, '.,:-', 0.5)
    for b in range(0x80, 0xC0):
        A.setdefault(0xC2, {})[b] = 7.0
        A.setdefault(0xC3, {})[b] = 7.0
        A.setdefault(0xE2, {})[b] = 5.0

    for s, row in A.items():
        for d, v in row.items():
            W['head'][s + 1, d] = v / rt3
