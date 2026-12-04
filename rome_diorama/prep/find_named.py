import pickle, sys, math
nodes, ways, rels = pickle.load(open('geo/osm_board.pkl', 'rb'))
KX = math.cos(math.radians(41.8905)) * 111319.5; KY = 111132.0
Q = sys.argv[1:]
def wpts(wid): return [nodes[n] for n in ways[wid][0] if n in nodes]
for q in Q:
    hits = []
    for wid, (nd, tg) in ways.items():
        n = tg.get('name', '') + ' | ' + tg.get('name:en', '')
        if q.lower() in n.lower():
            p = wpts(wid)
            if p: hits.append(('w', n[:60], p, tg))
    for rid, (mem, tg) in rels.items():
        n = tg.get('name', '') + ' | ' + tg.get('name:en', '')
        if q.lower() in n.lower():
            p = []
            for m in mem:
                if m[0] == 'way' and m[1] in ways and m[2] in ('outer', ''): p += wpts(m[1])
            if p: hits.append(('r', n[:60], p, tg))
    for k, n, p, tg in hits[:6]:
        la = [a for a, b in p]; lo = [b for a, b in p]
        cl, co = (min(la) + max(la)) / 2, (min(lo) + max(lo)) / 2
        print('%-14s %s %-60s c=(%.5f, %.5f) size %.0f x %.0f m  %s' % (q[:14], k, n, cl, co, (max(lo) - min(lo)) * KX, (max(la) - min(la)) * KY,
              {kk: tg[kk] for kk in ('historic', 'building', 'leisure', 'highway', 'tourism', 'amenity', 'place') if kk in tg}))
