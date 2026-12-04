import pickle, sys
def pl(p): return [list(p.exterior.coords)[:-1]] + [list(h.coords)[:-1] for h in p.interiors]
def gs(g): return list(g.geoms) if hasattr(g, 'geoms') else [g]
plates = pickle.load(open('prep/plates.pkl', 'rb'))
pickle.dump([(lv, za, zb, [pl(p) for p in polys]) for lv, za, zb, polys in plates], open('prep/plates_plain.pkl', 'wb'))
w = pickle.load(open('prep/rome_water.pkl', 'rb'))
pickle.dump({'water': [pl(p) for p in gs(w['water'].buffer(3.0))]}, open('prep/water_plain.pkl', 'wb'))
print('ok', sum(len(x[3]) for x in plates), 'plate polys')
