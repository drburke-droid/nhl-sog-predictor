"""Rome board geography: terrain (DSM -> approximate bare-earth DTM) and the Tiber, on a 5 m grid in board metres."""
import pickle, numpy as np, math
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Polygon, MultiPolygon
from shapely.ops import linemerge, polygonize, unary_union

LAT0, LAT1, LON0, LON1 = 41.866, 41.915, 12.446, 12.524
LATC, LONC = (LAT0 + LAT1) / 2, (LON0 + LON1) / 2
KX = math.cos(math.radians(LATC)) * 111319.5
KY = 111132.0
def xy(lat, lon): return ((lon - LONC) * KX, (lat - LATC) * KY)
X0, Y0 = xy(LAT0, LON0); X1, Y1 = xy(LAT1, LON1)
RES = 5.0
NX, NY = int(round((X1 - X0) / RES)) + 1, int(round((Y1 - Y0) / RES)) + 1
print('board %.0f x %.0f m, grid %d x %d' % (X1 - X0, Y1 - Y0, NX, NY))

# ---- terrain
dem = np.load('geo/fab.npy')   # FABDEM V1-2: Copernicus DEM with buildings and trees removed (Hawker et al. 2022, CC BY-NC-SA 4.0)
dsm_raw = np.load('geo/cop.npy')                       # pixel-is-point: (r, c) -> lat 42 - r/3600, lon 12 + c/3600
xs = X0 + np.arange(NX) * RES; ys = Y0 + np.arange(NY) * RES
gx, gy = np.meshgrid(xs, ys)                        # row 0 = south
lat = LATC + gy / KY; lon = LONC + gx / KX
r = (42.0 - lat) * 3600.0; c = (lon - 12.0) * 3600.0
dsm = ndi.map_coordinates(dsm_raw, [r, c], order=1)
fab = ndi.map_coordinates(dem, [r, c], order=1)
# bare earth from FABDEM, lightly smoothed (its 30 m cells carry some noise)
dtm = ndi.gaussian_filter(fab, 12 / RES)

# ---- the Tiber
nodes, ways, rels = pickle.load(open('geo/osm_corridor.pkl', 'rb'))
def way_line(wid):
    nd = ways[wid][0]; return LineString([xy(*nodes[n]) for n in nd if n in nodes])
def rel_poly(rid, big_inner_only=True):
    mem, tg = rels[rid]
    outer = [way_line(m[1]) for m in mem if m[0] == 'way' and m[1] in ways and m[2] in ('outer', '')]
    inner = [way_line(m[1]) for m in mem if m[0] == 'way' and m[1] in ways and m[2] == 'inner']
    po = unary_union(list(polygonize(linemerge(outer)))) if outer else None
    pi = [p for p in polygonize(linemerge(inner))] if inner else []
    pi = [p for p in pi if p.area > 2000] if big_inner_only else pi      # Tiber Island (not bridge piers)
    return po, pi
river, islands = rel_poly(5071)
north, _ = rel_poly(17258409)
south = Polygon([xy(*nodes[n]) for n in ways[23353973][0]])
cl = way_line(547426106)                                               # centreline (whole river)
gap = cl.buffer(52, cap_style=2).intersection(Polygon([(X0 - 500, 3e3 * 0 + 2000), (X1 + 500, 2000), (X1 + 500, Y1 + 800), (X0 - 500, Y1 + 800)]))
water = unary_union([river, north, south, gap])
for isl in islands: water = water.difference(isl)
board = Polygon([(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)])
water = water.intersection(board)
print('water area %.2f km2, islands %d (%.0f m2)' % (water.area / 1e6, len(islands), sum(i.area for i in islands)))

def raster(geom, val=255):
    im = Image.new('L', (NX, NY), 0); d = ImageDraw.Draw(im)
    gs = geom.geoms if hasattr(geom, 'geoms') else [geom]
    def pix(p): return [((x - X0) / RES, (y - Y0) / RES) for x, y in p]
    for g in gs:
        d.polygon(pix(g.exterior.coords), fill=val)
        for h in g.interiors: d.polygon(pix(h.coords), fill=0)
    return np.asarray(im) > 127                     # row 0 = south (we drew with y up, so rows follow y)
wmask = raster(water)
# the river surface sits at the water level; banks keep the DTM
print('dtm range %.1f..%.1f m, water dtm median %.1f' % (dtm.min(), dtm.max(), np.median(dtm[wmask])))
np.savez_compressed('prep/rome_geo.npz', dtm=dtm.astype(np.float32), dsm=dsm.astype(np.float32), water=wmask,
                    X0=X0, Y0=Y0, RES=RES, LATC=LATC, LONC=LONC, KX=KX, KY=KY)
pickle.dump({'water': water, 'islands': islands, 'centre': cl}, open('prep/rome_water.pkl', 'wb'))

# ---- preview: hillshade + 5 m contours + water, north up
def shade(z):
    gy_, gx_ = np.gradient(z, RES)
    az, alt = math.radians(315), math.radians(40)
    sl = np.arctan(np.hypot(gx_, gy_) * 2.0); asp = np.arctan2(-gx_, gy_)
    return np.clip(np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp), 0, 1)
for nm, z in (('dtm', dtm), ('dsm', dsm)):
    h = shade(z); base = np.clip((z - 5) / 70, 0, 1)
    rgb = np.dstack([0.55 + 0.4 * base, 0.5 + 0.35 * base, 0.35 + 0.2 * base]) * (0.45 + 0.55 * h[..., None])
    cont = (np.floor(z / 5) != np.floor(ndi.shift(z, (0, 1), order=0) / 5)) | (np.floor(z / 5) != np.floor(ndi.shift(z, (1, 0), order=0) / 5))
    rgb[cont] *= 0.6
    rgb[wmask] = (0.25, 0.4, 0.55)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)[::-1]).save('prep/preview_%s.png' % nm)
