"""v003: knowledge v2: stronger backoff smoothing, tempered deltas, determiner+content-word and after-link/punctuation patterns"""

import numpy as np, collections
def program(W, cfg, lib):
    FUNC = """the of and in a to is was for as by with that on are from his he it an at which be or this were has
have had not but also its their they one first her she been other who when more after all there two into can new
such some most than only over may would many between these no him up out about during time them used years both
later then so if will known three including while under however where made became century part name through
being well several world could what each any now same did use until early called before since found much
second very people against often state following between own us we our you your my me i do does done how why""".split()
    COMMON = """american city system life year war work government number national university history states
population group area united form family early major south large century north english king series music
book film language area company school county country example term people river town district day man men
women woman children member members church army party law power public general international
political military economic social cultural religious modern ancient original final main local central
western eastern northern southern british french german italian spanish russian chinese japanese indian
african european roman greek latin christian jewish muslim islamic catholic royal imperial federal
king queen emperor president minister prince lord duke bishop pope leader author writer poet artist
player team game games league club season championship football baseball olympic sport sports race
album song band single released record records singer television radio show episode movie director
actor actress novel story stories play poem magazine newspaper journal published publication press
science scientific theory theories research study studies physics chemistry biology mathematics
mathematical philosophy religion economics psychology medicine medical engineering technology computer
software hardware program programming data information network internet web page site code file
machine device devices design model method process function functions structure type types class
value values set sets point points line lines field fields space number numbers order unit units
energy mass light water air fire earth sun moon star stars planet planets species animal animals plant
plants human humans body cell cells disease health food drug drugs gene genes protein blood brain heart
island islands mountain mountains sea ocean lake region regions province capital village port coast
border land territory empire kingdom republic colony union nation nations independence revolution
battle war wars force forces troops navy air attack defeat victory peace treaty agreement conference
election elections vote parliament congress senate council court rights act constitution policy
movement organization organisation society association institute foundation committee agency service
services industry trade market economy money price tax bank business production product products
railway road station airport bridge building buildings house castle palace temple museum library
college education student students professor teacher degree award awards prize
age period era date event events end beginning start middle half late century centuries decade
january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday
important different common similar various several particular specific special certain possible
popular famous large small high low long short great little old young new good best better
able according across although among another around because become becomes began begin behind
believed below best better built came cannot carried case cases cause caused change changed changes
close come comes commonly considered contains continued control created current currently death
described despite developed development died difference due either end established even ever
every evidence example existence existing fact far few figure first followed form formed former
forms found founded four five six seven eight nine ten gave give given gives going got greater
growth held help here high himself however idea include included includes increase increased
influence instead introduced involved itself just keep key kind know knowledge known largely larger
largest last late later latter least led left less level like likely limited list little live lived
living long longer lost made mainly major make makes making many matter mean meaning means might
million billion thousand hundred moved must named nature near nearly necessary need needed never
next non normally note noted nothing notable off official officially once ones onto open opposed
original originally others otherwise outside part particularly past per perhaps place placed places
point position possible present presented previous primarily principle probably problem problems
produce produced provide provided provides purpose put quite range rather reached real reason
received recent recently referred refers region related relations relationship remain remained
remains replaced report reported represent required result resulted results return returned right
rise role rule ruled rules run said saw say says second see seen sense separate served set several
short shown side significant simple simply since single size small so sometimes son daughter wife
husband brother sister father mother born death married soon source sources special standard state
stated still strong subject successful such support supported system take taken takes taking
term terms than themselves therefore thing things think third those though thought three through
throughout thus together told took top total toward towards traditional true try turn turned two
type under understand unit unlike until upon use used useful uses using usually value various very
view views want way ways well went whether whole whose wide widely within without word words work
worked working works world write written wrote year yet young""".split()
    MORE = """ability absence academic accept access account accurate achieve acid action active activity actual
addition additional address administration adopted advance advantage affect agriculture aircraft allied
allow allowed almost alone along alphabet already alternative amount analysis ancestor angle announced
annual answer anthropology apparent appear appeared appears applied apply appointed approach approximately
architecture argued argument arms arrived article articles aspect assembly associated assumed astronomy
athletic atmosphere atomic attempt attention attributed audience authority automatic available average
avoid aware balance base based basic basis bear beautiful beginning behavior being belief belong
beneath benefit beyond bible biography bird birth black blue board boat bond bone border both bottom
boundary branch break brief bring broad broadcast brought budget build burned cabinet calculate
calendar call campaign canal cancer capable capacity capture carbon card care career carry cast
category cavalry celebrated cemetery census centre center ceremony chain chairman challenge chamber
champion chance chancellor channel chapter character characteristic charge charter chart chemical chief
child choice chosen circle circuit citation cited citizen civil claim claimed classic classical
classification clear clearly climate clinical closely cloud coal coalition coastal coffee cold
collapse collection collective colonial colonies color colour column combat combination combined
comedy command commander comment commercial commission common commonwealth communication communist
communities community compact comparison compete competition compiler complete completely complex
component composed composer composition compound comprehensive compression computation concentration
concept concern concerned concert conclude conclusion condition conditions conduct confirmed conflict
connected connection conquest conscious consensus consequence conservative consider considerable
consist consisting consists constant constitute constructed construction consumer consumption contact
contain contained containing contemporary content contest context continent continue continuing
contract contrast contribute contribution controversial controversy convention conventional conversion
converted convinced cooperation copper copy core corner corporation correct correspond cost counter
counterpart couple course cover coverage craft create creating creation creative creator creature
credit crew crime criminal crisis critic critical criticism criticized crop cross crowd crown crucial
crystal cultivation culture currency curve custom cycle daily damage dance danger dark database dead
deal dealing debate debt decided decision declared decline decrease dedicated deep defeated defence
defense defined definition delivered demand democracy democratic demonstrate density department
dependent depending depth derived descendants describe describes describing description desert designed
desire destroyed destruction detail detailed determine determined develop developing dialect diameter
differ differences differential difficult digital dimension direct directed direction directly disc
discover discovered discovery discrete discussed discussion dismissed disorder display dispute distance
distinct distinction distinguished distributed distribution diverse diversity divided divine division
doctor doctrine document domain domestic dominant dominated double doubt down dozen drama dramatic draw
drawn dream drive driven dry dual during duty dynasty eagle earlier earliest earned ease easily eastern
easy economist edge edited edition editor effect effective effects efficient effort egg elder elected
electric electrical electricity electron electronic element elements eliminate elite else elsewhere
emerged emergence emergency emission emotion emperor emphasis empirical employed employee empty enable
enacted encoded encounter encouraged encyclopedia enemy enforcement engage engine engineer enjoy
enormous enough ensure enter entered enterprise entertainment entire entirely entitled entity entrance
entry environment environmental episode equal equally equation equipment equivalent error escape
especially essay essential establish establishment estate estimate estimated ethnic evaluate evening
eventually everyday everything evolution exact exactly examination examine examined examples excellent
except exception excess exchange excluded exclusive executed execution executive exercise exhibit
exhibition exist existed exists exit expand expanded expansion expect expected expedition expense
experience experienced experiment experimental expert explain explained explanation explicit
exploration explore explosion export exposed exposure express expressed expression extend extended
extension extensive extent external extinct extra extract extreme extremely face facility factor
factory failed failure fair fairly faith fall false familiar fantasy farm farmer fashion fast fatal
fate fear feature featured features federation feed feel feeling fell fellow female feminist festival
fiction fifth fifty fight fighting figures fill filled filter finally finance financial find finding
findings fine finger finish finished firm fiscal fish fit fixed flag flat fled fleet flight flood floor
flow flower fluid fly focus focused folk follow follows font foot force forced foreign forest forever
forget formal format formation formerly formula fort forth forty forum forward fossil foster founder
fourth fraction fragment frame framework franchise free freedom freely frequency frequent frequently
fresh friend friendly friendship front frontier fruit fuel full fully fun functional fund fundamental
funding funeral furthermore fusion future gain galaxy gallery gap garden gas gate gather gauge gender
genealogy generally generate generation generator generic genetic genius genre gentle genuine
geographic geographical geography geological geometry gift giant girl glass global globe goal goat god
goddess gods gold golden gone gospel governed governing governor grace grade gradually graduate
graduated grain grammar grand grandson grant granted graph graphic grass grave gravity gray greatest
greatly green grew grid ground grounds grouped groups grow growing grown guard guerrilla guess guest
guidance guide guilty guitar gun habit habitat hair hall hand handle hands hang happen happened happy
harbor hard hardly harm harmony hat hate hazard head headed headquarters heading heal hear heard
hearing heat heaven heavily heavy height heir helicopter hence herald herb herd heritage hero heroic
herself hidden hide hierarchy highest highland highly highway hill hint hip hire historian historic
historical hit hobby hold holder holding hole holiday holy home homeland honor honour hope horizon
horizontal horn horror horse hospital host hostile hot hotel hour hours household housing hover huge
humanity humor hundreds hunger hunting hurricane hydrogen hypothesis ice icon ideal identical
identification identified identify identity ideology ignore illegal illness illustrate illustrated
image images imagination immediate immediately immense immigrant immigration immune impact imperial
implement implementation implication implied import importance impose impossible impression improve
improved improvement inability inch incident inclined including inclusion income incomplete
inconsistent incorporate incorporated increasing increasingly incredible indeed independent
independently index indicate indicated indicating indigenous individual individuals industrial
inevitable infant infantry infection inferior infinite inflation influential inform informal
infrastructure inhabitants inherent inherited initial initially initiative injury inland inner innocent
innovation input inquiry insect inside insight insisted inspection inspired install instance instant
institution instruction instrument instruments insurance intact integer integral integrated integration
intellectual intelligence intended intense intensity intent intention interaction interest interested
interesting interface interior intermediate internal interpretation interpreted interval intervention
interview intimate introduce introduction invaded invasion invented invention inventor inverse invest
investigate investigation investment invisible invitation involve involvement involves iron irregular
isolated issue issued issues item items jazz jet job join joined joint joke journalist journey joy
judge judgment judicial jump junction junior jurisdiction jury just justice justify""".split()
    PROPER = """Africa Europe Asia America Australia England France Germany Italy Spain Russia China Japan India
Canada Mexico Brazil Egypt Greece Rome London Paris Berlin Moscow Tokyo Washington Boston Chicago
California Texas York New Virginia Florida Scotland Ireland Wales Britain Poland Sweden Norway
Denmark Netherlands Belgium Switzerland Austria Hungary Turkey Iran Iraq Israel Syria Pakistan
Afghanistan Korea Vietnam Thailand Indonesia Argentina Chile Peru Colombia Cuba Portugal Ukraine
Romania Bulgaria Serbia Croatia Finland Iceland Nigeria Kenya Ethiopia Sudan Morocco Algeria Libya
Arabia Persia Soviet Union Kingdom United States Atlantic Pacific Mediterranean Caribbean Arctic
John William James George Charles Henry Robert Thomas Edward David Richard Joseph Michael Peter Paul
Louis Frederick Alexander Francis Arthur Albert Martin Frank Jack Smith Johnson Brown Jones Miller
Davis Wilson Taylor Anderson Jackson White Harris Thompson Mary Elizabeth Anne Margaret Catherine
Maria Napoleon Lincoln Jefferson Roosevelt Kennedy Churchill Hitler Stalin Lenin Darwin
Newton Einstein Shakespeare Aristotle Plato Socrates Jesus Christ God Bible Muhammad Islam
Christianity Church Empire Republic War World University College Institute Society Party President
King Queen Saint Mount River Lake Island City County State National International American British
French German Italian Spanish Russian Chinese Japanese Indian African European Roman Greek Latin
English Christian Jewish Muslim Catholic Protestant Orthodox Arabic Hebrew Dutch Swedish Polish
Royal Museum Library Press Times Act Constitution Congress Parliament House Senate Court
Internet Microsoft Windows Linux Unix Apple IBM Google Java Wikipedia""".split()

    PROSE = """
The history of the region began in the early part of the century, when the first settlers arrived from the north. It was one of the most important cities in the ancient world, and it remained the capital of the kingdom until the end of the war. According to the census, the population of the city was about one million people. 
He was born in London and was educated at the University of Cambridge, where he studied mathematics and philosophy. After the death of his father, he moved to the United States and became a professor at Harvard University. His best known work is a book on the theory of knowledge, which was published in 1923. She was the daughter of a wealthy merchant and married the king of France in 1533.
The term is often used to refer to any of a number of different things. In general, however, it is defined as the study of the structure and function of living organisms. There are many different types of this species, which can be found in most parts of the world. It is also known as the &quot;father of modern science&quot;.
During the Second World War, the island was occupied by German forces. In the years that followed, the government of the United Kingdom agreed to grant independence to its former colonies. The American Civil War was fought between the northern states and the southern states. The French Revolution led to the rise of Napoleon Bonaparte.
A computer is a machine that can be programmed to carry out sequences of arithmetic or logical operations automatically. The programming language was designed in the 1970s and is still widely used today. For example, the system can be used to store and process large amounts of data.
The album was released in 1985 and reached number one on the charts. The band has sold more than ten million records worldwide. The film was directed by an American director and starred several well-known actors. It won the Academy Award for Best Picture.
In mathematics, a function is a relation between a set of inputs and a set of possible outputs, such that each input is related to exactly one output. This means that the number of elements in the set is equal to the sum of the squares of the other two. 
Water is a chemical compound of hydrogen and oxygen. The atomic number of carbon is six. The speed of light in a vacuum is approximately 300,000 kilometres per second. Energy cannot be created or destroyed, but it can be converted from one form to another.
The climate is characterized by hot summers and cold winters, with an average annual rainfall of 600 mm. The country is bordered by Germany to the north, Italy to the south, and France to the west. Its economy is based mainly on agriculture, tourism and manufacturing industry. The official language is English, although many other languages are spoken throughout the country.
Some scholars have argued that there is no evidence for this view, while others believe that it was probably written by several different authors over a long period of time. As a result, the name has been used in a variety of ways. On the other hand, it should be noted that such claims are controversial.
"""
    MARKUP = [
     ("  </text>\n    </revision>\n  </page>\n  <page>\n    <title>", 14),
     ("</title>\n    <id>1", 14), ("</id>\n    <revision>\n      <id>1", 14), ("</id>\n      <timestamp>2005-", 7), ("</id>\n      <timestamp>2006-0", 7),
     ("<timestamp>2006-01-23T14:07:45Z</timestamp>\n      <contributor>\n        <username>", 8),
     ("<timestamp>2005-12-18T21:39:50Z</timestamp>\n      <contributor>\n        <ip>", 3),
     ("</username>\n        <id>", 8), ("</id>\n      </contributor>\n      ", 8), ("</ip>\n      </contributor>\n      ", 3),
     ("<minor />\n      <comment>", 6), ("<comment>/* External links */ ", 2), ("<comment>/* History */ ", 2),
     ("</comment>\n      <text xml:space=\"preserve\">", 8), ("\">#REDIRECT [[", 6), ("]]</text>\n    </revision>\n  </page>\n", 5),
     ("\n\n==See also==\n* [[", 8), ("\n\n==References==\n* ", 8), ("\n\n== External links ==\n\n* [", 8), ("]]\n* [[", 25),
     (".com/ Official website]\n* [", 3), (".org/wiki/", 2), (".html ", 3), (".edu/", 2), (".co.uk/", 2), (".php?id=", 1), ("://www.", 8),
     ("]]\n\n[[Category:", 8), ("]]\n[[Category:", 20), ("[[Category:19", 3), (" births]]\n[[Category:", 3), (" deaths]]\n", 3),
     ("\n\n[[de:", 4), ("]]\n[[es:", 4), ("]]\n[[fr:", 4), ("]]\n[[it:", 3), ("]]\n[[ja:", 3), ("]]\n[[nl:", 3), ("]]\n[[pl:", 3), ("]]\n[[pt:", 3), ("]]\n[[sv:", 3), ("]]\n[[zh:", 2),
     ("[[Image:", 6), (".jpg|thumb|right|200px|", 6), ("|thumb|250px|The ", 3), ("{{main|", 3), ("{{cite web|url=", 2), ("|title=", 3), ("{{fact}}", 1), ("{{stub}}\n", 2), ("-stub}}\n", 3), ("{{disambig}}", 2),
     ("&lt;ref&gt;", 4), ("&lt;/ref&gt; ", 4), ("&lt;br&gt;", 4), ("&lt;!-- ", 2), (" --&gt;", 2), ("&amp;nbsp;", 4), ("&amp;ndash; ", 2), ("&amp;mdash;", 2), (" &quot;The ", 5), ("&quot; ", 6), ("&quot;, ", 4), ("&quot;. ", 3), (" &amp; ", 3),
     ("{| class=&quot;wikitable&quot;\n|-\n! ", 3), ("\n|-\n| ", 10), (" || ", 8), ("align=&quot;center&quot; | ", 4), ("style=&quot;background:#", 2), ("\n|}\n\n", 3), ("colspan=&quot;2&quot;", 2), ("width=&quot;", 2),
     ("\n| name = ", 2), ("\n| image = ", 2), ("\n| birth_date = ", 1), ("\n\n== History ==\n\n", 5), ("==\n\nThe ", 10), ("===\n\nThe ", 6), ("\n\n===", 6), ("\n\n'''", 6), ("''' is a ", 6), ("''' (born [[", 3), ("''' was an [[", 3), (" is an [[American]] ", 3),
     ("'' and ''", 3), ("\n* '''", 3), ("\n** [[", 3), ("\n# ", 2), ("\n: ", 2), (")]], [[", 2),
     ("[[United States|American]] ", 3), ("[[World War II]]", 5), ("[[January 1]], [[19", 3), ("[[March 15]] - ", 2), ("\n* [[18", 3), ("\n* [[19", 6), ("]] - [[", 4), (" (d. [[1", 3), (" (b. [[1", 3), ("]], [[19", 5), (" in the [[19th century]]", 3), (" [[2004]], ", 3), (" in 1990s ", 2), (" (1887-1954) ", 3), (" (born 1946) ", 2), (" 10,000 ", 2), (" 25% of ", 2), (" km&amp;sup2;", 2),
     # what follows a closing link / bold / paragraph
     ("]] ", 60), ("]], ", 22), ("]]. ", 14), ("]].\n\n", 7), ("]] and [[", 14), ("]], [[", 12), ("]]'s ", 4), ("]]s ", 5), ("]])", 5), ("]]\n", 8), ("]]; ", 2),
     (". The ", 30), (". In ", 14), (". He ", 8), (". It ", 8), (". This ", 6), (".  The ", 5), (".\n\nThe ", 8), (".\n\nIn ", 5), (", and ", 14), (", but ", 4), (", which ", 8), (", the ", 12), (" of the ", 30), (" in the ", 20), (" to the ", 10), (" is a ", 10), (" such as ", 5), (" as well as ", 3), (" one of the ", 5),
    ]
    B = lambda s: s.encode('utf-8')
    segs = [(B(PROSE), 1.2)]
    for s,wt in MARKUP:
        segs.append((B(s), wt*0.8))
    words = []
    seen = set()
    for w in FUNC+COMMON+MORE:
        if w not in seen:
            seen.add(w); words.append(w)
    top = {'the':520,'of':290,'and':240,'in':210,'a':180,'to':190,'is':100,'was':100,'for':75,'as':75,'by':65,'with':60,'that':60,'on':55,'are':45,'from':45,'his':40,'he':40,'it':40,'an':32,'at':32,'which':32,'be':30,'or':30,'this':25,'were':25,'has':22}
    nfunc = len(set(FUNC))
    for r,w in enumerate(words):
        f = top.get(w, 420.0/(r+25))
        C_ = w.capitalize()
        for s,m in ((' '+w+' ',.70), (' '+w+', ',.07), (' '+w+'. ',.06), ('[['+w+']]',.04), ('. '+C_+' ',.05), (' [['+w+' ',.03), (' '+w+']] ',.03)):
            segs.append((B(s), f*m))
        if r >= nfunc and len(w) > 3:
            stem = w[:-1] if w.endswith('e') else w
            plural = w if w.endswith('s') else (w[:-1]+'ies' if w.endswith('y') and w[-2] not in 'aeiou' else w+'s')
            for s,m in ((' '+plural+' ',.10), (' '+stem+'ed ',.04), (' '+stem+'ing ',.04), (' '+w+'ly ',.015)):
                segs.append((B(s), f*m))
            # content words are what follows determiners and prepositions
            art = 'an ' if w[0] in 'aeiou' else 'a '
            for s,m in ((' the '+w+' ',.25), (' '+art+w+' ',.12), (' of '+w,.08), (' and '+w,.06), (' in '+w,.04)):
                segs.append((B(s), f*m))
    for r,w in enumerate(PROPER):
        f = 120.0/(r+40)
        for s,m in ((' '+w+' ',.4), ('[['+w+']]',.25), (' [['+w,.15), (' '+w+', ',.1), ('|'+w+']]',.05), (' the '+w+' ',.15), (' of '+w,.08), (' in '+w,.08), (' '+w+'n ' if w[-1]=='a' else ' '+w+'. ',.05)):
            segs.append((B(s), f*m))
    for y in range(1700,2007):
        f = 0.05 if y<1900 else (0.25 if y>=1990 else 0.12)
        segs += [(B(' in %d, ' % y), f), (B('[[%d]]' % y), f*1.5), (B(' %d) ' % y), f*.5)]

    leads = [0xC2,0xC3,0xC4,0xC5,0xC9,0xCA,0xCB,0xCE,0xCF,0xD0,0xD1,0xD7,0xD8,0xD9,0xE0,0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xEB,0xEC,0xEF]
    out = [10] + list(range(32,127)) + list(range(0x80,0xC0)) + leads
    V = len(out)+1
    cls = np.full(256, V-1)
    for i,b in enumerate(out): cls[b] = i

    N = 8
    counts = collections.defaultdict(lambda: collections.defaultdict(float))
    for s,wt in segs:
        L = len(s)
        for i in range(1,L):
            nxt = int(cls[s[i]])
            for n in range(1, min(N,i)+1):
                counts[s[i-n:i]][nxt] += wt

    p0 = np.exp(W['emb'][0, 322:322+V-1].astype(np.float64)); p0 = np.append(p0, 1e-4); p0 /= p0.sum()
    cache = {}
    def prob(ctx):
        if ctx in cache: return cache[ctx]
        parent = p0 if len(ctx)==1 else prob(ctx[1:])
        d = counts.get(ctx)
        if not d:
            r = parent
        else:
            v = np.zeros(V)
            for k,c in d.items(): v[k] = c
            a = 1.5*len(d) + 1.5
            r = (v + a*parent)/(v.sum() + a)
            r = 0.95*r + 0.05*parent
        cache[ctx] = r
        return r

    E = W['emb']
    cont = list(range(0x80,0xC0))
    for b in range(256):
        q = prob(bytes([b])).copy() if bytes([b]) in counts else p0.copy()
        rule = np.zeros(V); mix = 0.0
        if 48 <= b <= 57:
            for c,f in zip("0123456789 ,.]|-)</:TZ%s\n", [7,7,5,4,4,4,4,4,4,4, 14,6,5,9,5,4,3,2,2,1,1,1,3,2]):
                rule[cls[ord(c)]] += f
            mix = .7
        elif b in leads:
            for c in cont: rule[cls[c]] = 1
            if b == 0xC3:
                for c,f in zip([0xA9,0xA1,0xB3,0xB6,0xBC,0xAD,0xA8,0xA4,0xB1,0xA7],[10,5,4,4,4,3,3,3,2,2]): rule[cls[c]] += f
            if b == 0xE2: rule[cls[0x80]] += 150
            mix = .93
        elif 0x80 <= b < 0xC0:
            for c,f in ((' ',30),(']',8),('a',5),('e',4),('n',5),('r',5),('s',4),('i',3),('l',3),('t',3),('o',2),('|',3),(',',3),('\n',2),(')',2)): rule[cls[ord(c)]] += f
            for c in cont: rule[cls[c]] += .5
            for c in (0xC3,0xD0,0xD1,0xD7,0xD8,0xE3,0xE4,0xE5): rule[cls[c]] += 4
            mix = .6
        if mix:
            q = (1-mix)*q + mix*rule/rule.sum()
        q = 0.99*q + 0.01*p0
        E[b, 322:322+V] = np.log(q)
        cache[bytes([b])] = q

    n_neur = 4*cfg.d_mlp - 256
    cand = []
    for k in sorted((k for k in counts if len(k)>1), key=len):
        tot = sum(counts[k].values())
        if tot < 0.6: continue
        q = prob(k); par = prob(k[1:])
        cand.append((tot**0.9 * float(np.sum(q*np.log(q/par))), k))
    cand.sort(reverse=True)
    chosen = sorted((k for _,k in cand[:n_neur]), key=len)
    cs = set(chosen)

    C = W['emb'][:256, 0:32].astype(np.float64)
    W1 = [np.zeros((512, cfg.d_mlp), np.float32) for _ in range(4)]
    b1 = [np.full(cfg.d_mlp, -1.0, np.float32) for _ in range(4)]
    W2 = [np.zeros((cfg.d_mlp, 512), np.float32) for _ in range(4)]
    S = 2.0
    order = np.random.default_rng(0).permutation(len(chosen))
    for j,ci in enumerate(order):
        k = chosen[ci]
        l, u = divmod(int(j), cfg.d_mlp)
        n = len(k)
        for back in range(n):
            W1[l][32*back:32*back+32, u] = S*C[k[n-1-back]]
        b1[l][u] = -S*(n-0.5)
        par = k[1:]
        while len(par) > 1 and par not in cs: par = par[1:]
        d = np.log(prob(k)) - np.log(prob(par))
        W2[l][u, 322:322+V] = np.clip(0.9*d, -6, 6)
    for l in range(4):
        W['L%d.w1'%l][:] = W1[l]; W['L%d.b1'%l][:] = b1[l]; W['L%d.w2'%l][:] = W2[l]
