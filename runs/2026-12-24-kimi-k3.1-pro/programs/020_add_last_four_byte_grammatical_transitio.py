"""v020: Add last-four-byte grammatical transition circuits with conservative odds"""
def program(W, cfg, lib):
    import numpy as np
    specs=[
      ('of ','t',.34),('in ','t',.24),('on ','t',.24),('to ','t',.20),
      ('and ','t',.16),('for ','t',.17),('with ','t',.17),('from ','t',.17),
      ('at ','t',.20),('by ','t',.20),('as ','t',.14),('is ','a',.17),
      ('was ','a',.17),('it ','i',.24),('this ','i',.20),('he ','w',.19),
      ('they ','w',.24),('we ','a',.20),('you ','a',.28),('there ','i',.20),
      ('has ','b',.24),('have ','b',.24),('had ','b',.24),('can ','b',.24),
      ('could ','b',.24),('would ','b',.24),('should ','b',.24),('may ','b',.22),
      ('might ','b',.22),('must ','b',.22),('will ','b',.22),('shall ','b',.22),
      ('one ','o',.24),('part ','o',.24),('such ','a',.14),('which ','i',.14),
      ('who ','w',.14),('according ','t',.20),('between ','t',.20),('during ','t',.18),
      ('f th','e',.66),('n th','e',.62),('o th','e',.60),('d th','e',.60),
      ('r th','e',.58),('e th','e',.58),('f a','n',.30),('is a','n',.30),
      ('or a','n',.25),('be a','n',.25)
    ]
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','\n','[',']','{','}'];ci={c:j for j,c in enumerate(chars)}
    outchars=list('abcdefghijklmnopqrstuvwxyz')+[' '];outscale=4*np.sqrt(1.03)/np.sqrt(384.)
    for n,(ctx,t,desired) in enumerate(specs,start=8):
        ctx=ctx[-4:]
        W['L5.w1'][:,n]=0;W['L5.w2'][n,:]=0;L=len(ctx)
        for k,ch in enumerate(ctx):
            lag=L-1-k
            if lag==0:
                W['L5.w1'][ord(ch),n]+=1/19.35
                if 'a'<=ch<='z':W['L5.w1'][ord(ch.upper()),n]+=1/19.35
            else:
                j=ci[ch]
                if lag==3 and j>=31:continue
                W['L5.w1'][257+32*(lag-1)+j,n]+=1/1.22
        W['L5.w1'][256,n]=-(L-.5)/1.935
        z=W['head'][ord(ctx[-1]),:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max());p/=p.sum();old=p[ord(t)]
        boost=np.log(desired/(1-desired))-np.log(old/(1-old))
        W['L5.w2'][n,352+outchars.index(t)]=np.clip(boost,-5,5)*outscale*.5
