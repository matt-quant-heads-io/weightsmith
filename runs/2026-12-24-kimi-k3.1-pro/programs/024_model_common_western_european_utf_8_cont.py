"""v024: Model common Western European UTF-8 continuation bytes after C2 and C3"""
def program(W, cfg, lib):
    import numpy as np
    z=W['head'][:256,:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    dist={
      0xC3:{0xA9:.12,0xA8:.05,0xA0:.04,0xA7:.03,0xB4:.03,0xAE:.04,0xAB:.02,0xAF:.02,0xB6:.06,0xBC:.06,0xA1:.05,0xAD:.04,0xB3:.04,0xBA:.03,0xB1:.04,0xA4:.06,0xAA:.02,0xB8:.02,0xA6:.02,0xB9:.01,0xBE:.01},
      0xC2:{0xA0:.18,0xA3:.07,0xA9:.08,0xAE:.05,0xB0:.14,0xB1:.03,0xB2:.03,0xB3:.02,0xA7:.03,0xB5:.02,0xBB:.02,0xAB:.02,0xB7:.02,0xAD:.015,0xAA:.015,0xBA:.015,0xBC:.01,0xBD:.01,0xBE:.01,0xA1:.01,0xBF:.01}
    }
    for lead,d in dist.items():
        q=p[lead]*.20
        for b,v in d.items():q[b]+=v
        q/=q.sum();p[lead]=q
    W['head'][:256,:256]=(np.log(np.maximum(p,1e-15))/np.sqrt(384.)).astype(np.float32)
