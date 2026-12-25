"""v006: Add high-confidence single-target word and suffix completion circuits"""
def program(W, cfg, lib):
    import numpy as np
    # (context, next byte, desired probability): high-confidence English completions.
    specs=[
      ('th','e',.62), ('the',' ',.48), (' the',' ',.72),
      ('an','d',.32), ('and',' ',.82), (' and',' ',.90),
      ('to',' ',.42), (' to',' ',.62), ('of',' ',.65), (' of',' ',.84),
      ('in',' ',.28), ('is',' ',.62), (' is',' ',.84), ('as',' ',.48),
      ('was',' ',.88), ('for',' ',.76), ('are',' ',.82), ('not',' ',.86),
      ('can',' ',.65), ('will',' ',.86), ('with',' ',.88), (' wit','h',.92),
      ('from',' ',.90), ('that',' ',.84), ('this',' ',.84), ('they',' ',.90),
      ('were',' ',.90), ('have',' ',.72), ('hav','e',.80),
      ('ing',' ',.64), ('ion',' ',.52), ('tio','n',.94), ('atio','n',.97),
      ('ment',' ',.58), ('ness',' ',.84), ('less',' ',.82),
      ('able',' ',.72), ('ible',' ',.72), ('ally',' ',.84),
      ('whi','c',.70), ('whic','h',.94), ('hich',' ',.88),
      ('woul','d',.95), ('ould',' ',.88), ('shou','l',.90), ('houl','d',.92),
      ('abou','t',.92), ('bout',' ',.84), ('thei','r',.94), ('heir',' ',.88),
      ('ough',' ',.55), ('ight',' ',.65), ('igh','t',.82),
      ('ain',' ',.35), ('ain','t',.20), ('ound',' ',.60),
      ('oun','t',.32), ('ount',' ',.50), ('oun','d',.22),
      ('ear',' ',.25), ('ear','t',.18), ('ear','l',.16),
      ('ick',' ',.72), ('ack',' ',.65), ('ock',' ',.65),
      ('ove','r',.35), ('ver',' ',.38), ('her','e',.30),
      ('all',' ',.40), ('ell',' ',.42), ('ill',' ',.38),
      ('ess',' ',.60), ('ass',' ',.55), ('oss',' ',.55),
      ('[[' ,'[',.05) # intentionally weak placeholder, overwritten below if absent
    ]
    # Drop the non-linguistic placeholder; bracket syntax is handled separately.
    specs=specs[:-1]
    base=np.exp(W['head'][:256,:256].astype(float)*np.sqrt(384.)); base/=base.sum(axis=1,keepdims=True)
    outchars=list('abcdefghijklmnopqrstuvwxyz')+[' ','[',']','{','}']
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','\n','[',']','{','}']; ci={c:j for j,c in enumerate(chars)}
    rulemap={}
    for ctx,t,p in specs:
        L=len(ctx)
        if (L,ctx,t) not in rulemap: rulemap[(L,ctx,t)]=p
    memo={}
    def dist(ctx):
        if len(ctx)==1:return base[ord(ctx)]
        if ctx in memo:return memo[ctx]
        p=dist(ctx[1:]).copy()
        for (L,c,t),desired in rulemap.items():
            if L==len(ctx) and c==ctx:
                old=p[ord(t)]; b=np.log(desired/(1-desired))-np.log(old/(1-old))
                p*=np.exp(b*(np.arange(256)==ord(t)))
                p/=p.sum()
        memo[ctx]=p;return p
    for M in ('w1','w2'):W['L0.'+M].fill(0)
    for h in range(3):
        W['L0.wk'][256,64*h:64*h+64]=W['L0.wk'][97,64*h:64*h+64]
        W['L0.wv'][256,64*h:64*h+32]=-1/np.sqrt(384/1.01)
    hcur=19.35;hc=1.935;hp=1.49; outscale=4*np.sqrt(1.03)/np.sqrt(384.)
    strength=3.0
    for n,(ctx,t,desired) in enumerate(specs):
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
        parent=dist(ctx[1:]); old=parent[ord(t)]
        boost=np.log(desired/(1-desired))-np.log(old/(1-old))
        j=outchars.index(t)
        W['L0.w2'][n,352+j]=np.clip(boost,-5,5)*outscale*strength
