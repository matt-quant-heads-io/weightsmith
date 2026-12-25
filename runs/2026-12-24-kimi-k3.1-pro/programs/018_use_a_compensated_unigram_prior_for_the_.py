"""v018: Use a compensated unigram prior for the BOS-only first-byte prediction"""
def program(W, cfg, lib):
    import numpy as np
    p=np.full(256,2e-6)
    f={'e':12.7,'t':9.1,'a':8.2,'o':7.5,'i':7,'n':6.7,'s':6.3,'h':6.1,'r':6,'d':4.3,'l':4,'c':2.8,'u':2.8,'m':2.4,'w':2.4,'f':2.2,'g':2,'y':2,'p':1.9,'b':1.5,'v':.98,'k':.77,'j':.15,'x':.15,'q':.095,'z':.074}
    total=sum(f.values())
    for ch,v in f.items():p[ord(ch)]=.69*v/total;p[ord(ch.upper())]=.038*v/total
    p[32]=.146;p[10]=.009;p[9]=.0005
    for ch in '0123456789':p[ord(ch)]=.0019
    marks={'[':.009,']':.009,'{':.003,'}':.003,'<':.006,'>':.006,'|':.007,'=':.006,'&':.003,';':.003,'#':.002,"'":.005,'*':.002,'.':.006,',':.006,'-':.003,'(':.002,')':.002,'"':.0015,':':.0015,'/':.0015,'!':.0004,'?':.0004,'%':.0003,'+':.0003,'_':.0005}
    for ch,v in marks.items():p[ord(ch)]=v
    for b in range(128,256):p[b]=.00002
    p[0xC2]=.0007;p[0xC3]=.0007;p/=p.sum()
    U=np.full(257,-20.);U[:256]=np.log(p);U/=np.sqrt(384.)
    # Normal tokens have 0.1 of this constant; BOS has 1.0.
    W['head'][:256,:]-=.1*W['head'][:256,:]*0 + 0  # keep explicit array semantics below
    W['head'][:256,:]-=.1*U[None,:].astype(np.float32)
    W['head'][256,:]=U.astype(np.float32)
