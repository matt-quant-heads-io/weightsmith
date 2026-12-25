"""v022: Add calibrated high-precision whole-word and suffix ending circuits"""
def program(W, cfg, lib):
    import numpy as np
    specs=[
      (' the',.72),(' and',.90),(' of',.85),(' to',.65),(' is',.88),(' was',.90),
      (' for',.82),('with',.88),('from',.90),('that',.85),('this',.85),('they',.90),
      ('were',.90),('have',.75),(' are',.85),(' not',.90),(' can',.70),('will',.90),
      ('ing',.65),('tion',.70),('ment',.65),('ness',.85),('able',.75),('ally',.85),
      ('here',.65),('hich',.88),('ould',.88),('bout',.85),('heir',.88),('ween',.85),
      ('ause',.85),('ough',.55),('ring',.65),('ding',.60),('ited',.60),('tory',.75),
      ('ical',.70),('cial',.70),('onal',.60),('omic',.60),('ican',.65),('ench',.60)
    ]
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','\n','[',']','{','}'];ci={c:j for j,c in enumerate(chars)}
    outchars=list('abcdefghijklmnopqrstuvwxyz')+[' '];outscale=4*np.sqrt(1.03)/np.sqrt(384.)
    for n,(ctx,desired) in enumerate(specs,start=56):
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
        z=W['head'][ord(ctx[-1]),:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max());p/=p.sum();old=p[32]
        boost=np.log(desired/(1-desired))-np.log(old/(1-old))
        W['L5.w2'][n,378]=np.clip(boost,-5,5)*outscale
