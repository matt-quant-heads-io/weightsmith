"""v006: Build a clean single-layer lexicon trigram table without class suppression"""
def program(W, cfg, lib):
    import numpy as np
    from collections import defaultdict
    words='''
    the of and to in a is that for it as was with be by on not he i this are or his from at which but have an had they you were their one all we can her has there been if more when will would who so no what out up its about into than them could other some these time only two may then do first any my now such like our over man me even most made after also did many before must through back years where much your way well down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three
    use part general during known united national second war until called high government house american british french family white south north east west new york city area place group number system form water power country large small important early later following including often several among within without around across became become given example university century history political social economic military international public local human control service services common different based name named order end point hand home side head far near open close free full whole half real true left young personal certain present past future english german russian japanese china india europe european africa african asia asian canada australian roman greek latin egypt egyptian
    company companies business market money price cost value industry industrial trade financial bank oil gas energy land air sea river lake mountain island coast desert forest farm agriculture food plant animals animal species bird fish horse dog cat body blood brain heart eye feet foot hair skin bone disease health medicine medical death born died live lived living age child children mother father son daughter brother sister wife husband king queen prince lord emperor empire dynasty crown royal court
    book books written wrote read author literature music musical song songs art artist painting film films television radio show series game games play played player team sport sports football baseball basketball olympic church god religion religious temple christian jewish muslim islam catholic protestant bishop pope school education teacher student students study science scientific physics chemistry biology mathematics mathematical computer technology machine engineering theory method methods research knowledge language languages word words speak spoke writing letter letters
    law legal court case cases rights rule rules according act party parties election elected vote president minister parliament congress senate democratic republican liberal conservative policy foreign office officer official army navy force forces soldier soldiers battle peace attack defeated victory revolution independence treaty union league council assembly leader leading member members organization organizations movement society class population
    line lines station stations road roads railway train trains car cars ship ships boat aircraft plane flight transport building buildings bridge tower castle palace museum room door window wall walls street square garden park center centre town village district region province capital cities site location located map border southern northern eastern western
    light dark black red blue green yellow brown gold silver iron steel copper metal stone wood glass paper fire earth wind snow rain winter summer spring autumn night morning evening today tomorrow yesterday hour hours minute minutes month months week weeks daily annual date january february march april june july august september october november december
    say says said tell told think thought felt feel found find gave give gives take took make makes made went goes gone seen saw see comes came coming began begin begun kept keep hold held turn turned brought bring set put run ran move moved stand stood sit sat fell fall fallen grew grow grown lost lose won win paid pay meet met led lead heard hear
    work works worked working use uses used using call called calling include includes included including produce produced production product products develop developed development change changed changing increase increased increasing decrease decreased follow followed following remain remained remaining become becomes becoming appear appeared appears seemed seem requires require required provide provided provides support supported supporting receive received receiving allow allowed allowing create created creating establish established
    strong stronger strongest weak big bigger biggest small smaller smallest large larger largest high higher highest low lower lowest long longer longest short shorter shortest old older oldest young younger youngest new newer newest early earlier earliest late later latest best better worse worst hard harder hardest easy easily difficult possible impossible necessary available similar different same various single double triple multiple main major minor primary secondary special specific particular current modern ancient traditional typical usual unusual rare common normal natural original
    information data record records report reports list lists table tables image images media file files page pages section sections category categories link links reference references external source sources content text article articles edit edited version versions user users project projects wiki wikipedia encyclopedia website web internet software hardware network digital video audio
    character characters story stories novel novels poem poems poetry drama theatre theater author authors published publisher publishing edition editions print printed press newspaper newspapers magazine magazines journal journals document documents library libraries
    album albums band bands musician musicians singer singers composer composed orchestra instrument instruments piano guitar violin drum drums performance performed concert concerts chart charts hit hits release released recording recordings label labels
    actor actress actors director directed producer producers cinema award awards academy role roles episode episodes season seasons broadcast broadcasting channel channels
    league clubs club match matches championship championships tournament tournaments cup medal medals coach score scored scoring goal goals stadium race races racing driver drivers
    species genus evolution evolutionary natural selection tree trees flower flowers leaf leaves seed seeds crop crops wild wildlife habitat habitats conservation environment environmental climate weather temperature temperatures
    cell cells gene genes genetic dna protein proteins molecule molecules chemical chemicals element elements compound compounds reaction reactions acid acids atom atoms atomic nuclear electron electrons gravity magnetic electric electricity wave waves radiation quantum relativity
    doctor doctors hospital hospitals patient patients treatment treatments drug drugs surgery surgical infection infections virus viruses bacterial bacteria cancer diabetes syndrome symptoms chronic acute
    college colleges university universities academic faculty education educational degree degrees bachelor master doctorate graduate graduated teaching learning learned course courses subject subjects examination examinations
    philosophy philosophical philosopher philosophers logic logical ethical ethics moral morality politics economy economies economics sociology cultural culture cultures anthropology archaeological archaeology historical historian historians medieval renaissance contemporary
    architecture architectural architect architects designed design designs construction constructed style styles gothic baroque classical victorian artistic sculpture sculptures painted painter painters portrait portraits gallery galleries collection collections
    administration administrative governor governors mayor mayors municipal municipality county counties parish parishes district districts territory territories territorial federal state states provincial province provinces national nationals
    locomotive locomotives passenger passengers freight cargo port ports harbor harbour dock docks canal canals route routes traffic travel travellers travelers tourism tourist tourists
    mountain mountains valley valleys hill hills plain plains plateau volcanic volcano volcanoes earthquake earthquakes ocean oceans coastal coastline bay bays strait straits cape tributary tributaries stream streams creek creeks reservoir reservoirs dam dams
    armies naval marine marines squadron squadrons regiment regiments battalion battalions division divisions brigade brigades commander commanders command commanded general generals admiral admirals captain captains colonel lieutenant sergeant private troops artillery cavalry infantry siege sieges campaign campaigns invasion invasions occupation occupied
    churches cathedral cathedrals abbey abbeys monastery monasteries chapel chapels saint saints sacred holy faith faithful spiritual prayer prayers worship mission missions missionary missionaries bible biblical testament gospel gospels christ jesus mary
    kingdom kingdoms monarch monarchy throne heir heirs succession succeeded reign reigned duke duchess earl baron noble nobles nobility peer peers parliamentary constitutional constitution constitutions
    settlement settlements settled settlers colonists colony colonies colonial colonization independent autonomous autonomy republic republics democracy empire empires imperial empress caliph sultan shah tsar
    commercial commerce merchant merchants trading traded export exports import imports manufactured manufacturing manufacture factory factories mining mine mines coal textile textiles cotton wool sugar coffee tea tobacco rice wheat corn
    researcher researchers institute institutes institution institutions laboratory laboratories experiment experiments experimental observation observations evidence analysis analytical statistical statistics average rate rates ratio ratios percentage percent total totals amount amounts figure figures
    problem problems question questions answer answers reason reasons result results effect effects cause causes process processes condition conditions situation situations event events example examples fact facts idea ideas term terms meaning meanings definition definitions description descriptions
    type types kind kinds sort sorts variety varieties standard standards model models pattern patterns structure structures structural function functions functional operation operations operational practice practices practical principle principles concept concepts
    '''.split()
    words=list(dict.fromkeys(words)); r=np.arange(1,len(words)+1,dtype=float)
    p=(r+4)**-1.05; p/=p.sum(); rng=lib.rng(1729)
    text=' '.join(rng.choice(np.array(words),size=120000,p=p).tolist())
    counts=defaultdict(lambda:defaultdict(float))
    allowed=set('abcdefghijklmnopqrstuvwxyz ')
    for i in range(2,len(text)):
        c=text[i-2:i]; t=text[i]
        if t in allowed and all(x in allowed for x in c): counts[c][t]+=1

    base=np.exp(W['head'][:256,:256].astype(float)*np.sqrt(384.)); base/=base.sum(axis=1,keepdims=True)
    outchars=list('abcdefghijklmnopqrstuvwxyz')+[' ','[',']','{','}']; outidx=np.array(list(map(ord,outchars)))
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','\n','[',']','{','}']; ci={c:j for j,c in enumerate(chars)}
    for M in ('w1','w2'): W['L0.'+M].fill(0)
    for h in range(3):
        W['L0.wk'][256,64*h:64*h+64]=W['L0.wk'][97,64*h:64*h+64]
        W['L0.wv'][256,64*h:64*h+32]=-1/np.sqrt(384/1.01)
    items=sorted(counts.items(),key=lambda kv:-sum(kv[1].values()))
    hcur=19.35; hc=1.935; hp=1.49; outscale=4*np.sqrt(1.03)/np.sqrt(384.)
    for n,(ctx,d) in enumerate(items[:cfg.d_mlp]):
        total=sum(d.values()); model=np.zeros(256)
        for ch,v in d.items(): model[ord(ch)]=v
        model=outidx*0 # allocate cleanly below
        model=np.zeros(256)
        for ch,v in d.items(): model[ord(ch)]=v
        model/=model.sum()
        parent=base[ord(ctx[-1])]; sp=parent[outidx].sum()
        alpha=min(.82,total/(total+12.0))
        q=parent.copy(); q[outidx]=(1-alpha)*parent[outidx]+alpha*sp*model[outidx]
        boost=np.log(np.maximum(q[outidx],1e-15)/np.maximum(parent[outidx],1e-15))
        a,b=ctx
        W['L0.w1'][ord(b),n]+=1/hcur
        if 'a'<=b<='z': W['L0.w1'][ord(b.upper()),n]+=1/hcur
        W['L0.w1'][257+ci[a],n]=1/hp
        W['L0.w1'][256,n]=-1.5/hc
        W['L0.w2'][n,352:383]=np.clip(boost,-5,5)*outscale
