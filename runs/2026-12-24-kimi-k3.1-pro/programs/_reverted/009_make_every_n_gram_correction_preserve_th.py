"""v009: Make every n-gram correction preserve the parent mass of unmodelled byte classes"""
def program(W, cfg, lib):
    import numpy as np
    # Recover each stored context and its individual-character logit increments.
    chars = list('abcdefghijklmnopqrstuvwxyz') + [' ', '\n', '[', ']', '{', '}']
    outchars = list('abcdefghijklmnopqrstuvwxyz') + [' ', '[', ']', '{', '}']
    outidx = np.array(list(map(ord,outchars)))
    base = np.exp(W['head'][:256,:256].astype(np.float64)*np.sqrt(384.0))
    base /= base.sum(axis=1,keepdims=True)
    outscale = 4.0*np.sqrt(1.03)/np.sqrt(384.0)
    strength = 2.0
    rules = {}
    for layer in range(cfg.n_layer):
        w1=W[f'L{layer}.w1']; w2=W[f'L{layer}.w2']
        for n in range(cfg.d_mlp):
            if not np.any(w2[n,352:383]): continue
            L = int(round(-float(w1[256,n])*1.935+0.5))
            ctx=['?']*L
            for k in range(L):
                lag=L-1-k
                if lag==0:
                    ids=np.flatnonzero(np.abs(w1[:256,n])>1e-8)
                    lower=[i for i in ids if 97<=i<=122]
                    if lower: ctx[k]=chr(lower[0])
                    else:
                        ids32=[i for i in ids if i in (10,32,91,93,123,125)]
                        if ids32: ctx[k]=chr(ids32[0])
                else:
                    start=257+32*(lag-1); end=start+(32 if lag<3 else 31)
                    ids=np.flatnonzero(np.abs(w1[start:end,n])>1e-8)
                    if len(ids): ctx[k]=chars[ids[0]]
            if '?' in ctx: continue
            ctx=''.join(ctx)
            rules[(L,ctx)] = w2[n,352:383].astype(np.float64)/(strength*outscale), (layer,n)

    memo={1:{}}
    def dist(ctx):
        L=len(ctx)
        if L==1: return base[ord(ctx)]
        if ctx in memo.setdefault(L,{}): return memo[L][ctx]
        p=dist(ctx[1:]).copy()
        rule=rules.get((L,ctx))
        if rule is not None:
            b=rule[0]
            r=np.exp(np.clip(b,-6,6))
            sq=float(np.sum(p[outidx]*r)); sp=float(np.sum(p[outidx]))
            # Preserve the parent's aggregate unsupported mass exactly.
            p[outidx] *= r*(sp/max(sq,1e-15))
            p /= p.sum()
        memo[L][ctx]=p
        return p

    # Process parents before children so memoized distributions include their
    # newly mass-preserving corrections.
    for L in (2,3,4):
        for (ll,ctx),(boost,(layer,n)) in list(rules.items()):
            if ll!=L: continue
            p=dist(ctx[1:])
            r=np.exp(np.clip(boost,-6,6))
            sq=float(np.sum(p[outidx]*r)); sp=float(np.sum(p[outidx]))
            other=np.log(max(sq,1e-15)/max(sp,1e-15))
            W[f'L{layer}.w2'][n,383]=other*strength*outscale
            dist(ctx)
