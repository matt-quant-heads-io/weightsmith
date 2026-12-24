"""v019: conservative knowledge merge: 700 neurons reassigned, strong prior on old model, new text = common phrases + linked prose"""

import numpy as np, collections
def program(W, cfg, lib):
    TEXT = """of the in the to the on the and the for the at the by the with the from the that the as the is a was a is the was the of a in a to be has been have been had been was born in is one of the one of the most some of the part of the as well as such as the according to the end of the known as the referred to as is known as was one of the at the time of in order to the number of the use of due to the as a result for example however in addition there are there is it is it was they are they were which is which was who was he was she was it has also been can be used may be would be will be could be should be not only but also more than less than at least the first the second the most other than in which of which by which during the period after the death before the until the between the and in the early 20th century in the late 19th century in the United States of the United Kingdom in the United Nations of the Soviet Union the Roman Catholic Church the Second World War 
The '''[[Roman Empire]]''' was the [[government]] of the [[ancient Rome|ancient Romans]] after the [[Roman Republic]]. Its [[capital]] was [[Rome]], and later [[Constantinople]]. The [[emperor]] had control of the [[army]] and the [[Roman Senate|Senate]]. Many of the [[language]]s of [[Europe]], such as [[French language|French]], [[Spanish language|Spanish]] and [[Italian language|Italian]], developed from [[Latin]].
In [[physics]], '''energy''' is a [[physical quantity]] that can be assigned to every [[particle]]. The [[theory of relativity]], developed by [[Albert Einstein]], describes the relationship between [[space]] and [[time]]. Scientists have discovered that the [[universe]] is expanding.
'''Christianity''' is a [[monotheism|monotheistic]] [[religion]] based on the life and teachings of [[Jesus]] as presented in the [[New Testament]]. Its followers are known as [[Christians]]. There are many different [[Christian denomination|denominations]], including the [[Catholic Church]], the [[Eastern Orthodox Church]], and various [[Protestantism|Protestant]] churches.
Although the company was originally founded to produce equipment for the military, it soon began developing products for the general public. Today it provides a wide range of services throughout North America, and its headquarters are located in [[New York City]]. Critics have pointed out several problems with this approach, particularly regarding its effectiveness.
He returned to England the following year and continued writing until his death. His work influenced many later writers, especially those interested in political and social questions. She received several awards for her performance, including an [[Academy Awards|Oscar]] nomination.
"""
    leads = [0xC2,0xC3,0xC4,0xC5,0xC9,0xCA,0xCB,0xCE,0xCF,0xD0,0xD1,0xD7,0xD8,0xD9,0xE0,0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xEB,0xEC,0xEF]
    out = [10] + list(range(32,127)) + list(range(0x80,0xC0)) + leads
    V = len(out)+1
    cls = np.full(256, V-1)
    for i,b in enumerate(out): cls[b] = i
    LG = slice(322, 322+V)
    C = W['emb'][:256, 0:32].astype(np.float64)
    nl = cfg.d_mlp
    old = {}; where = {}
    for l in range(4):
        for u in range(nl if l < 3 else nl-256):
            n = int(round(float(-W['L%d.b1'%l][u])/2 + 0.5))
            if n < 2: continue
            w1 = W['L%d.w1'%l][:256, u]
            key = bytes(int(np.argmax(C @ w1[32*j:32*j+32])) for j in range(n-1, -1, -1))
            old[key] = W['L%d.w2'%l][u, LG].astype(np.float64); where[key] = (l,u)
    E = W['emb'][:256, LG].astype(np.float64)
    def sm(x):
        p = np.exp(x - x.max()); return p/p.sum()
    ocache = {}
    def old_logit(k):
        if len(k)==1: return E[k[0]]
        if k not in ocache:
            r = old_logit(k[1:])
            if k in old: r = r + old[k]
            ocache[k] = r
        return ocache[k]
    s = TEXT.encode('utf-8')
    counts = collections.defaultdict(lambda: collections.defaultdict(float))
    for i in range(1, len(s)):
        x = int(cls[s[i]])
        for n in range(1, min(8,i)+1):
            counts[s[i-n:i]][x] += 1.0
    def kl_of(p,q): return float(np.sum(p*np.log((p+1e-12)/(q+1e-12))))
    newv = []
    for k,d in counts.items():
        tot = sum(d.values())
        if len(k) < 2 or k in old or tot < 3: continue
        v = np.zeros(V)
        for c,x in d.items(): v[c] = x
        q = sm(old_logit(k))
        p = (v + 6.0*q)/(tot + 6.0)
        newv.append((tot * kl_of(p,q) * 0.85**(len(k)-2), k, p))
    newv.sort(key=lambda t: t[0], reverse=True)
    newv = newv[:700]
    # update old neurons whose context occurs in the new text
    for k,(l,u) in where.items():
        d = counts.get(k)
        if not d: continue
        v = np.zeros(V)
        for c,x in d.items(): v[c] = x
        q = sm(old_logit(k)); a = 3.0*len(d) + 10
        p = (v + a*q)/(v.sum() + a)
        W['L%d.w2'%l][u, LG] += np.log(p+1e-12) - np.log(q+1e-12)
    # victims: the longest contexts with the smallest effect
    victims = sorted(old, key=lambda k: kl_of(sm(old_logit(k)), sm(old_logit(k[1:]))) * 0.6**(len(k)-2))
    victims = [k for k in victims if k not in counts][:len(newv)]
    for k,(_,nk,p) in zip(victims, newv):
        l,u = where[k]; n = len(nk)
        W['L%d.w1'%l][:, u] = 0
        for back in range(n):
            W['L%d.w1'%l][32*back:32*back+32, u] = 2.0*C[nk[n-1-back]]
        W['L%d.b1'%l][u] = -2.0*(n-0.5)
        W['L%d.w2'%l][u, :] = 0
        W['L%d.w2'%l][u, LG] = np.clip(np.log(p+1e-12) - old_logit(nk), -3, 4)
