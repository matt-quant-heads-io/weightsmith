"""v007: Build escaped markup chains with semicolon, ampersand, exclamation, and hyphen outputs"""
def program(W, cfg, lib):
    import numpy as np
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','&',';','-','!','[']
    outchars=list('abcdefghijklmnopqrstuvwxyz')+[' ',';','&','!','-']
    ci={c:j for j,c in enumerate(chars)}
    W['L0.wv'].fill(0);W['L0.wo'].fill(0)
    for h in range(3):
        start=257+32*h;width=32 if h<2 else 31
        for j,ch in enumerate(chars[:width]):
            bs=[ord(ch)]
            if 'a'<=ch<='z':bs.append(ord(ch.upper()))
            for b in bs:W['L0.wv'][b,64*h+j]=1/np.sqrt(384/1.01)
            W['L0.wo'][64*h+j,start+j]=.1
    W['head'][352:,:]=0
    for j,ch in enumerate(outchars):W['head'][352+j,ord(ch)]=1
    for b in range(256):
        if chr(b) not in outchars:W['head'][383,b]=1
    for h in range(3):
        W['L0.wk'][256,64*h:64*h+64]=W['L0.wk'][97,64*h:64*h+64]
        W['L0.wv'][256,64*h:64*h+32]=-1/np.sqrt(384/1.01)
    specs=[
      ('&lt',';',.96),('&gt',';',.96),('&amp',';',.96),
      ('&lt;','b',.24),('&lt;','!',.22),('&lt;','r',.10),
      ('lt;b','r',.94),('t;br','&',.94),(';br&','g',.90),('br&g','t',.96),('r&gt',';',.96),
      ('lt;r','e',.90),('t;re','f',.92),(';ref','&',.92),('ref&','g',.90),('ef&g','t',.96),('f&gt',';',.96),
      ('lt;!','-',.96),('t;!-','-',.96),(';!--',' ',.28),
      ('--','&',.42),('--&','g',.85),('--&g','t',.95),('-&gt',';',.96)
    ]
    base=np.exp(W['head'][:256,:256].astype(float)*np.sqrt(384.));base/=base.sum(axis=1,keepdims=True)
    memo={}
    def dist(ctx):
        if len(ctx)==1:return base[ord(ctx)]
        if ctx in memo:return memo[ctx]
        p=dist(ctx[1:]).copy()
        for c,t,d in specs:
            if c==ctx:
                old=p[ord(t)];boost=np.log(d/(1-d))-np.log(old/(1-old))
                p*=np.exp(boost*(np.arange(256)==ord(t)));p/=p.sum()
        memo[ctx]=p;return p
    for M in ('w1','w2'):W['L0.'+M].fill(0)
    hcur=19.35;hc=1.935;hp=1.22;outscale=4*np.sqrt(1.03)/np.sqrt(384.);strength=2.
    for n,(ctx,t,d) in enumerate(specs):
        L=len(ctx)
        for k,ch in enumerate(ctx):
            lag=L-1-k
            if lag==0:
                W['L0.w1'][ord(ch),n]+=1/hcur
                if 'a'<=ch<='z':W['L0.w1'][ord(ch.upper()),n]+=1/hcur
            else:
                j=ci[ch]
                if lag==3 and j>=31:continue
                W['L0.w1'][257+32*(lag-1)+j,n]+=1/hp
        W['L0.w1'][256,n]=-(L-.5)/hc
        old=dist(ctx[1:])[ord(t)];boost=np.log(d/(1-d))-np.log(old/(1-old))
        W['L0.w2'][n,352+outchars.index(t)]=np.clip(boost,-6,6)*outscale*strength
