"""v006: Install sparse hand-written English completion rules with class-mass-preserving backoff"""
def program(W, cfg, lib):
    import numpy as np
    # BOS is a real boundary key, not a zero-score key. Negative values prevent
    # n-gram gates from treating boundary/self attention as an earlier letter.
    for h in range(3):
        W['L0.wk'][256,64*h:64*h+64] = W['L0.wk'][ord('a'),64*h:64*h+64]
        W['L0.wv'][256,64*h:64*h+32] = -1.0/np.sqrt(384.0/1.01)

    # Hand-written successor rankings for common English contexts. These are
    # deliberately sparse and much more peaked than the root bigram table.
    pair = {
      'th':'eiao ur', 'he':' rnaelidms', 'in':' gtdescai', 'er':' eiasoynt',
      'an':' dgtsecaiy', 're':' sdantpcml', 'on':' setgacl', 'ou':' trnls pgd',
      'nt':' esi aor', 'es': ' steai', 'or':' etasdi', 'st':' eiaorus',
      'en':' tscedga', 'at':' eit aos', 'ro':'ndsvtpmc', 'ti':'onceasv',
      'io':'nsrut', 'ng':' esta', 'al':' lie s at', 'le':' sdanrt',
      'te':' drsnam', 'it':' ieyh as', 'de':' nrsdat', 'co':'nmlurvps',
      'to':' nrpwmd', 'hi':'sctnlge', 'is':' tseha', 'si':'onvtcda',
      'li':'ntcaevs', 'di':'ntscaev', 'ni':'ntcavs', 'ri':'neastcv',
      'se':' nsadtce', 'pe':' arnctd', 'ne':' swartd', 've':' rnsadl',
      'me':' nartsd', 'wi':'tnlsd', 'be':' cseantr', 'wh':'ieoa',
      'sh':' eiaou', 'ch':' eaiot', 'pr':'oeai', 'br':'oaeiu',
      'tr':'aeiou', 'cl':'aeoiu', 'pl':'aeiou', 'sp':'eaior',
      'sc':'ihaoer', 'qu':'iaeou', 'ck':' esi a', 'ld':' es a',
      'nd':' esai', 'll':' ei osa', 'ss':' ei au', 'pp':'eoail',
      'mm':'aeiou', 'ff':'eioa ', 'gh':' teio', 'ow':' nes i',
      'ay':' se a', 'ey':' se', 'ed':' sea', 'ur':' eiatn',
      'ct':' ioaue', 'rt':' eiaso', 'rd':' sea', 'wn':' sea',
      'lm':'e', 'lk':' e', 'mp':' ealio', 'ns':' etia', 'pt':' eio',
      'rg':' eai', 'rl':' eiy', 'rm':' ea i', 'rn':' eia '
    }
    triple = {
      ' th':'eiaou', 'the':' nrmsea', 'thi':'snrc', 'tha':'tn',
      ' of':' ', ' to':' nrpw', ' in':' gtdsc', ' an':'d gtc',
      'and':' ', ' is':' ', ' as':' s', 'was':' ', 'for':' em',
      'her':' eai', 'ere':' sna', 'ear':' lte', 'ati':'onv',
      'tio':'n', 'ion':' sa', 'ing':' st', 'ent':' esai',
      'men':'t s', 'ver':' yeasi', 'con':'tsdceg', 'pro':'dvtpmc',
      'pre':'spvcd', 'com':'pemai', 'oun':'tdsc', 'iti':'onve',
      'ers':' ', 'ies':' ', 'est':' ', 'ful':' ',
      'ome':' s', 'ave':' ', 'his':' ', 'hav':'e',
      'whi':'c', 'hat':' e', 'wit':'h', 'rom':' ',
      'ore':' s', 'wor':'ldk', 'all':' sy', 'not':' ',
      'can':' ', 'will':' ', 'een':' ', 'und':' e',
      'sta':'t', 'ate':' s', 'ter':' ', 'int':'e',
      'ati':'onv', 'ure':' ', 'igh':'t', 'oug':'h',
      'ght':' ', 'nce':' ', 'nce':' ', 'ove':' ',
      'eve':'n r', 'ame':' ', 'ime':' ', 'ine':' ',
      'ick':' ', 'ack':' ', 'ock':' ', 'uch':' ',
      '[[':'abcdefghijklmnopqrstuvwxyz', '{{':'abcdefghijklmnopqrstuvwxyz'
    }
    quad = {
      ' the':' ', ' thi':'s', ' tha':'t', ' wit':'h', 'with':' ',
      'from':' ', 'that':' ', 'have':' ', 'were':' ', 'this':' ',
      'they':' ', 'thei':'r', 'ther':'eai', 'atio':'n', 'tion':' s',
      'sion':' ', 'less':' ', 'ness':' ', 'ment':' s', 'able':' ',
      'ible':' ', 'ally':' ', 'ical':' ', 'ing ':'abcdefghijklmnopqrstuvwxyz',
      'for ':'the', 'and ':'the', 'to ':'the', 'of ':'the',
      'oun':'t', 'atio':'n', 'ture':' ', 'ough':' ',
      'ight':' ', 'ould':' ', 'ingl':'e', 'land':' ',
      'ning':' ', 'ring':' ', 'sing':' ', 'king':' ',
      'over':' ', 'nder':' ', 'ount':' ', 'ount':' ',
      'ener':'a', 'cent':' ', 'stat':'e', 'pres':'i',
      'gove':'r', 'erne':'d', 'coun':'t', 'ntry':' ',
      'hist':'o', 'stor':'y', 'unit':'e', 'nate':'d',
      'lion':' ', 'lion ':'abcdefghijklmnopqrstuvwxyz'
    }
    rules = []
    for ctx,s in pair.items(): rules.append((2,ctx,s,.82,.70))
    for ctx,s in triple.items(): rules.append((3,ctx,s,.88,.68))
    for ctx,s in quad.items(): rules.append((4,ctx,s,.90,.68))
    # Remove accidental duplicate contexts, keeping the first definition.
    rules = list({(L,c):(L,c,s,a,d) for L,c,s,a,d in rules}.values())
    rules.sort(key=lambda r:(r[0],r[1]))

    base = np.exp(W['head'][:256,:256].astype(np.float64)*np.sqrt(384.0))
    base /= base.sum(axis=1,keepdims=True)
    outchars = list('abcdefghijklmnopqrstuvwxyz') + [' ', '[', ']', '{', '}']
    outidx = np.array(list(map(ord,outchars)))
    chars = list('abcdefghijklmnopqrstuvwxyz') + [' ', '\n', '[', ']', '{', '}']
    ci={c:j for j,c in enumerate(chars)}
    rulemap={(L,c):(s,a,d) for L,c,s,a,d in rules}
    memo={}
    def dist(ctx):
        if len(ctx)==1: return base[ord(ctx)]
        if ctx in memo: return memo[ctx]
        p=dist(ctx[1:]).copy()
        spec=rulemap.get((len(ctx),ctx))
        if spec:
            s,alpha,decay=spec
            m=np.zeros(256)
            seen=[]
            for ch in s:
                if ch not in seen: seen.append(ch)
            for j,ch in enumerate(seen): m[ord(ch)]=decay**j
            m=outidx*0 # placeholder replaced below without changing shape
            m=np.zeros(256)
            for j,ch in enumerate(seen):
                if ord(ch) in outidx: m[ord(ch)]=decay**j
            m[outidx] /= m[outidx].sum()
            sp=p[outidx].sum()
            p[outidx]=(1-alpha)*p[outidx]+alpha*sp*m[outidx]
            p/=p.sum()
        memo[ctx]=p
        return p

    for M in ('w1','w2'): W['L0.'+M].fill(0)
    for i in range(1,cfg.n_layer):
        for M in ('w1','w2'): W[f'L{i}.{M}'].fill(0)
    hcur=19.35; hconst=1.935; hprev=1.49
    outscale=4*np.sqrt(1.03)/np.sqrt(384.)
    for n,(L,ctx,s,alpha,decay) in enumerate(rules[:cfg.d_mlp]):
        w1=W['L0.w1']; w2=W['L0.w2']
        for k,ch in enumerate(ctx):
            lag=L-1-k
            if lag==0:
                w1[ord(ch),n]+=1/hcur
                if 'a'<=ch<='z': w1[ord(ch.upper()),n]+=1/hcur
            else:
                j=ci[ch]
                if lag==3 and j>=31: continue
                w1[257+32*(lag-1)+j,n]+=1/hprev
        w1[256,n]=-(L-.5)/hconst
        parent=dist(ctx[1:]); q=dist(ctx)
        boost=np.log(np.maximum(q[outidx],1e-15)/np.maximum(parent[outidx],1e-15))
        w2[n,352:383]=np.clip(boost,-5,5)*outscale
