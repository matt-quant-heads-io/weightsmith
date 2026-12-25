"""v006: Populate six MLPs with a hierarchical lexicon-based 2-to-5-gram backoff model"""
def program(W, cfg, lib):
    import numpy as np
    from collections import defaultdict

    # A hand-written, roughly frequency-ordered English lexicon. It is a
    # linguistic prior, not text or statistics taken from the evaluation data.
    words = '''
    the of and to in a is that for it as was with be by on not he i this are or his from at which but have an had they you were their one all we can her has there been if more when will would who so no what out up its about into than them could other some these time only two may then do first any my now such like our over man me even most made after also did many before must through back years where much your way well down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three
    use part general during known united national second war until called high government house american british french family white south north east west new york city area place group number system form water power country large small important early later following including often several among within without around across became become given taken given example including university century history political social economic military international public local human control service services common different based name named order end point hand home side head far near open close free full whole half real true left young personal certain present past future english german russian japanese china india europe european africa african asia asian canada australian roman greek latin egypt egyptian
    company companies business market money price cost value industry industrial trade financial bank oil gas energy land air sea river lake mountain island coast desert forest farm agriculture food plant animals animal species bird fish horse dog cat body blood brain heart eye feet foot hair skin bone disease health medicine medical death born died live lived living age child children mother father son daughter brother sister wife husband king queen prince lord emperor empire dynasty crown royal court
    book books written wrote read author literature music musical song songs art artist painting film films television radio show series game games play played player team sport sports football baseball basketball olympic church god religion religious temple christian jewish muslim islam catholic protestant bishop pope school education teacher student students study science scientific physics chemistry biology mathematics mathematical computer technology machine engineering theory method methods research knowledge language languages word words speak spoke writing letter letters
    law legal court case cases rights right rule rules according act party parties election elected vote president minister parliament congress senate democratic republican liberal conservative policy foreign office officer official army navy force forces soldier soldiers battle peace attack defeated victory revolution independence treaty union league council assembly leader leading member members organization organizations movement society class population
    line lines station stations road roads railway train trains car cars ship ships boat aircraft plane flight transport building buildings bridge tower castle palace museum room door window wall walls street square garden park center centre town village district region province capital cities site sites location located map maps border northward southern northern eastern western
    light dark black red blue green yellow brown gold silver iron steel copper metal stone wood glass paper fire earth wind snow rain winter summer spring autumn night morning evening today tomorrow yesterday hour hours minute minutes month months week weeks daily annual date dates january february march april june july august september october november december
    say says said tell told think thought felt feel found find gave give give gives take took make makes made went goes gone seen saw see sees comes came come coming began begin begun kept keep hold held held turn turned brought bring bring set put run ran move moved stand stood sit sat fell fall fallen grew grow grown lost lose won win win paid pay meet met met met led lead lead read heard hear hear
    work works worked working use uses used using called call calling include includes included including produce produced production product products develop developed development change changed changing increase increased increasing decrease decreased follow followed following remain remained remaining become becomes becoming appear appeared appears seemed seem seems require required requires provide provided provides support supported supporting receive received receiving allow allowed allowing create created creating establish established established
    strong stronger strongest weak weaker big bigger biggest small smaller smallest large larger largest high higher highest low lower lowest long longer longest short shorter shortest old older oldest young younger youngest new newer newest early earlier earliest late later latest best better worse worst hard harder hardest easy easily difficult possible impossible necessary available similar different same various single double triple multiple main major minor primary secondary special specific particular specific current modern ancient traditional typical usual unusual rare common normal natural original
    able unable clear clearly complete completely direct directly final finally general generally however therefore thus although though despite instead either neither whether upon towards toward against among per via etc mr mrs dr st sir mr president professor
    information data record records report reports list lists table tables image images media file files page pages section sections category categories link links reference references external source sources content text article articles edit edited version versions user users project projects wiki wikipedia encyclopedia website web internet software hardware network digital video audio
    character characters character's story stories novel novels poem poems poetry drama theatre theater author authors published publisher publishing edition editions print printed press newspaper newspapers magazine magazines journal journals document documents library libraries
    album albums band bands musician musicians singer singers song composer composed orchestra instrument instruments piano guitar violin drum drums performance performed concert concerts chart charts hit hits release released released recording recordings label labels
    actor actress actors director directed produced producer producers cinema award awards academy emmy grammy role roles played playing episode episodes season seasons broadcast broadcasting channel channels network networks
    league leagues club clubs match matches championship championships tournament tournaments cup cups medal medals gold silver bronze coach coaches score scored scoring goal goals season seasons stadium stadiums race races racing driver drivers horse horses
    species genus family order class kingdom evolution evolutionary natural selection plant plants tree trees flower flowers leaf leaves seed seeds crop crops wild wildlife habitat habitats conservation environment environmental climate weather temperature temperatures
    cell cells gene genes genetic dna protein proteins molecule molecules chemical chemicals element elements compound compounds reaction reactions acid acids atom atoms atomic nuclear electron electrons energy force forces gravity magnetic electric electricity wave waves radiation quantum relativity
    doctor doctors hospital hospitals patient patients treatment treatments drug drugs surgery surgical infection infections virus viruses bacterial bacteria cancer diabetes syndrome symptoms chronic acute
    school schools college colleges university universities academic faculty education educational degree degrees bachelor master doctorate graduate graduated students student teaching learning learned course courses subject subjects examination examinations
    philosophy philosophical philosopher philosophers logic logical ethical ethics moral morality political politics economy economies economics social sociology cultural culture cultures anthropology archaeological archaeology history historical historian historians ancient medieval renaissance modern contemporary
    architecture architectural architect architects designed design designs construction constructed style styles gothic baroque classical victorian art arts artistic sculpture sculptures painted painter painters portrait portraits gallery galleries collection collections
    administration administrative governor governors mayor mayors municipal municipality county counties parish parishes district districts territory territories territorial federal federal state states provincial province provinces national nationals international
    railway railways locomotive locomotives passenger passengers freight cargo port ports harbor harbour dock docks canal canals route routes traffic travel travellers travelers tourism tourist tourists
    mountain mountains valley valleys hill hills plain plains plateau volcanic volcano volcanoes earthquake earthquakes ocean oceans sea seas coastal coastline bay bays strait straits channel channels cape river rivers tributary tributaries stream streams creek creeks lake lakes reservoir reservoirs dam dams
    army armies military naval marine marines air aircraft squadron squadrons regiment regiments battalion battalions division divisions brigade brigades commander commanders command commanded officer officers general generals admiral admirals captain captains major colonel lieutenant sergeant private troops artillery cavalry infantry siege sieges campaign campaigns invasion invasions occupation occupied
    church churches cathedral cathedrals abbey abbeys monastery monasteries parish parishes chapel chapels saint saints sacred holy faith faithful spiritual prayer prayers worship mission missions missionary missionaries bible biblical testament gospel gospels christ jesus mary
    kingdom kingdoms monarch monarchy throne heir heirs succession succeeded reign reigned reigning duke duchess earl baron noble nobles nobility peer peers parliament parliamentary constitutional constitution constitutions
    settlement settlements settled settlers colonists colony colonies colonial colonization independence independent autonomous autonomy republic republics democratic democracy empire empires imperial emperor empress caliph sultan shah tsar
    market markets commercial commerce merchant merchants trading traded export exports import imports manufactured manufacturing manufacture factory factories industrial industry industries mining mine mines coal gold silver copper iron steel textile textiles cotton wool sugar coffee tea tobacco rice wheat corn
    research researcher researchers institute institutes institution institutions laboratory laboratories experiment experiments experimental observation observations evidence analysis analytical statistical statistics average rate rates ratio ratios percentage percent total totals amount amounts figure figures
    problem problems question questions answer answers reason reasons result results effect effects cause causes process processes condition conditions situation situations event events example examples fact facts idea ideas term terms meaning meanings definition definitions description descriptions
    type types kind kinds sort sorts variety varieties standard standards model models pattern patterns structure structures structural function functions functional operation operations operational practice practices practical principle principles concept concepts
    quality qualities quantity quantities property properties material materials physical chemical biological psychological social cultural political economic technical technological professional personal private public civil criminal military medical musical historical geographical
    '''.split()
    # Preserve order and remove accidental duplicates.
    words = list(dict.fromkeys(words))
    nwords = len(words)
    rank = np.arange(1, nwords+1, dtype=np.float64)
    probs = (rank+4.0)**-1.05
    probs /= probs.sum()
    rng = lib.rng(1729)
    sample = rng.choice(np.array(words), size=100000, p=probs)
    text = ' '.join(sample.tolist())

    allowed = set('abcdefghijklmnopqrstuvwxyz ')
    counts = {L:defaultdict(lambda:defaultdict(float)) for L in (2,3,4)}
    for i in range(4, len(text)):
        target = text[i]
        if target not in allowed: continue
        for L in (2,3,4):
            ctx = text[i-L:i]
            if len(ctx) == L and all(c in allowed for c in ctx):
                counts[L][ctx][target] += 1.0

    # Original bigram distributions are the root backoff distributions.
    base = np.exp(W['head'][:256,:256].astype(np.float64)*np.sqrt(384.0))
    base /= base.sum(axis=1,keepdims=True)
    outchars = list('abcdefghijklmnopqrstuvwxyz') + [' ', '[', ']', '{', '}']
    outidx = np.array(list(map(ord,outchars)))
    represented = np.zeros(256,dtype=bool); represented[outidx] = True

    qdist = {2:{},3:{},4:{}}
    totals = {L:{c:sum(d.values()) for c,d in counts[L].items()} for L in (2,3,4)}
    smooth = {2:6.0, 3:4.0, 4:3.0}

    def parent_for(ctx):
        L = len(ctx)
        if L == 2:
            return base[ord(ctx[-1])]
        pctx = ctx[1:]
        if L-1 in qdist and pctx in qdist[L-1]:
            return qdist[L-1][pctx]
        return parent_for(pctx)

    # Compute recursively interpolated distributions. Unsupported-byte shape is
    # inherited from the parent, exactly matching the final 'other' basis.
    for L in (2,3,4):
        for ctx, d in counts[L].items():
            parent = parent_for(ctx)
            n = totals[L][ctx]
            alpha = n/(n+smooth[L])
            model = np.zeros(256)
            for ch,v in d.items(): model[ord(ch)] = v/n
            q = (1-alpha)*parent + alpha*model
            qdist[L][ctx] = q

    # Frequent contexts first, with parents before children on ties. This uses
    # only the synthetic lexicon prior to allocate the 6*1536 available neurons.
    candidates = []
    for L in (2,3,4):
        for ctx in counts[L]: candidates.append((totals[L][ctx],L,ctx))
    candidates.sort(key=lambda z:(-z[0],z[1],z[2]))
    selected=[]; selected_set=set()
    capacity = cfg.n_layer*cfg.d_mlp
    for n,L,ctx in candidates:
        okay = True
        for pl in range(2,L):
            pctx = ctx[L-pl:]
            if pctx in counts[pl] and (pl,pctx) not in selected_set:
                okay=False; break
        if not okay: continue
        selected.append((L,ctx)); selected_set.add((L,ctx))
        if len(selected) >= capacity: break

    chars = list('abcdefghijklmnopqrstuvwxyz') + [' ', '\n', '[', ']', '{', '}']
    ci = {c:j for j,c in enumerate(chars)}
    for name in [f'L{i}.{m}' for i in range(cfg.n_layer) for m in ('w1','w2')]:
        W[name].fill(0)

    # Expected normalized feature amplitudes after the three attention heads.
    hcur = 19.35; hconst = 1.935; hprev = 1.49
    outscale = 4.0*np.sqrt(1.03)/np.sqrt(384.0)
    for rule,(L,ctx) in enumerate(selected):
        layer = rule//cfg.d_mlp
        neuron = rule%cfg.d_mlp
        w1 = W[f'L{layer}.w1']; w2 = W[f'L{layer}.w2']
        for k,ch in enumerate(ctx):
            lag = L-1-k
            if lag == 0:
                w1[ord(ch),neuron] += 1.0/hcur
                if 'a' <= ch <= 'z': w1[ord(ch.upper()),neuron] += 1.0/hcur
            else:
                j = ci[ch]
                if lag == 3 and j >= 31: continue
                w1[257+32*(lag-1)+j,neuron] += 1.0/hprev
        w1[256,neuron] = -(L-0.5)/hconst

        parent = parent_for(ctx)
        q = qdist[L][ctx]
        # Increment from the parent distribution to this order's distribution.
        boost = np.zeros(32)
        boost[:31] = np.log(np.maximum(q[outidx],1e-15)/np.maximum(parent[outidx],1e-15))
        pu = 1.0-parent[outidx].sum(); qu = 1.0-q[outidx].sum()
        boost[31] = np.log(max(qu,1e-15)/max(pu,1e-15))
        boost = np.clip(boost,-6.0,6.0)
        w2[neuron,352:384] = boost*outscale
