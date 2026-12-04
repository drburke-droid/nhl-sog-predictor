import os, glob, pickle, xml.etree.ElementTree as ET
nodes, ways, rels = {}, {}, {}
for fn in sorted(glob.glob('osm/*.osm')):
    for ev, el in ET.iterparse(fn, events=('end',)):
        if el.tag == 'node':
            nodes[int(el.get('id'))] = (float(el.get('lat')), float(el.get('lon')))
            tg = {t.get('k'): t.get('v') for t in el.findall('tag')}
            if tg: nodes[('t', int(el.get('id')))] = tg
            el.clear()
        elif el.tag == 'way':
            ways[int(el.get('id'))] = ([int(n.get('ref')) for n in el.findall('nd')], {t.get('k'): t.get('v') for t in el.findall('tag')})
            el.clear()
        elif el.tag == 'relation':
            rels[int(el.get('id'))] = ([(m.get('type'), int(m.get('ref')), m.get('role')) for m in el.findall('member')],
                                       {t.get('k'): t.get('v') for t in el.findall('tag')})
            el.clear()
print(len(nodes), len(ways), len(rels))
pickle.dump((nodes, ways, rels), open('osm_corridor.pkl', 'wb'))
for rid, (mem, tg) in rels.items():
    if tg.get('natural') == 'water' or tg.get('waterway') in ('river', 'riverbank') or 'Tevere' in tg.get('name', ''):
        print('REL', rid, tg.get('type'), tg.get('natural'), tg.get('water'), tg.get('waterway'), tg.get('name'), len(mem),
              sum(1 for m in mem if m[0] == 'way' and m[1] in ways))
for wid, (nd, tg) in ways.items():
    if tg.get('natural') == 'water' or tg.get('waterway') in ('river', 'riverbank'):
        print('WAY', wid, tg.get('natural'), tg.get('water'), tg.get('waterway'), tg.get('name'), len(nd), nd[0] == nd[-1])
