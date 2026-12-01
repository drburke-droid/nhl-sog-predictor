"""A map of Canada and the United States (Natural Earth, public domain) for the Robertson segment, drawn
with PIL in a Lambert conformal conic projection (Statistics Canada's parallels, 49 and 77 N).

    img = draw(view, a_canada, a_us, pins)   # view = (lon_c, lat_c, km_across)
    python canada.py                          # fetch the map data into out/data
"""
import os, json, math, functools
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "out", "data")
W, H = 1920, 1080
R_E = 6371.0


def _lcc_setup(lat1=49.0, lat2=77.0, lat0=63.390675, lon0=-91.866667):
    p1, p2, p0 = map(math.radians, (lat1, lat2, lat0))
    n = math.log(math.cos(p1) / math.cos(p2)) / math.log(math.tan(math.pi / 4 + p2 / 2) / math.tan(math.pi / 4 + p1 / 2))
    Fk = math.cos(p1) * math.tan(math.pi / 4 + p1 / 2) ** n / n
    rho0 = R_E * Fk / math.tan(math.pi / 4 + p0 / 2) ** n
    return n, Fk, rho0, math.radians(lon0)


N, FK, RHO0, LON0 = _lcc_setup()

NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
FILES = {"ne_50m_admin_0_countries.geojson": "ne_50m_admin_0_countries.geojson",
         "ne_50m_admin_1.geojson": "ne_50m_admin_1_states_provinces.geojson",
         "ne_50m_lakes.geojson": "ne_50m_lakes.geojson"}


def fetch():
    """download the Natural Earth layers into out/data (once)"""
    import urllib.request
    os.makedirs(DATA, exist_ok=True)
    for local, remote in FILES.items():
        p = os.path.join(DATA, local)
        if not os.path.exists(p):
            urllib.request.urlretrieve(NE + remote, p)


def proj(lon, lat):
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    rho = R_E * FK / np.tan(np.pi / 4 + lat / 2) ** N
    th = N * (lon - LON0)
    return rho * np.sin(th), RHO0 - rho * np.cos(th)


@functools.lru_cache(None)
def countries():
    gj = json.load(open(os.path.join(DATA, "ne_50m_admin_0_countries.geojson")))
    out = {}
    for f in gj["features"]:
        name = f["properties"].get("ADMIN")
        if name not in ("Canada", "United States of America", "Mexico", "Greenland", "Cuba"):
            continue
        out[name] = _rings(f["geometry"])
    return out


@functools.lru_cache(None)
def lakes():
    gj = json.load(open(os.path.join(DATA, "ne_50m_lakes.geojson")))
    out = []
    for f in gj["features"]:
        g = f["geometry"]
        rings = _rings(g)
        xs = np.concatenate([xy[:, 0] for _, xy in rings])
        ys = np.concatenate([xy[:, 1] for _, xy in rings])
        if xs.min() > -4000 and xs.max() < 4000 and ys.min() > -4000 and ys.max() < 3000:
            out.append(rings)
    return out


@functools.lru_cache(None)
def provinces():
    gj = json.load(open(os.path.join(DATA, "ne_50m_admin_1.geojson")))
    out = []
    for f in gj["features"]:
        if f["properties"].get("admin") in ("Canada", "United States of America"):
            out.append((f["properties"].get("admin"), f["properties"].get("name"), _rings(f["geometry"])))
    return out


def _rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    rings = []
    for poly in polys:
        for k, ring in enumerate(poly):
            a = np.array(ring)
            x, y = proj(a[:, 0], a[:, 1])
            rings.append((k == 0, np.stack([x, y], 1)))
    return rings


def draw(view, a_ca=1.0, a_us=1.0, pins=(), prov=0.6, size=(W, H), bg=(17, 18, 20)):
    """view: (lon, lat, km across). pins: [(lon, lat, label, colour, alpha)]"""
    lon_c, lat_c, km = view
    cx, cy = proj(lon_c, lat_c)
    s = size[0] / km

    def scr(xy):
        return [(size[0] / 2 + (x - cx) * s, size[1] / 2 - (y - cy) * s) for x, y in xy]
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im, "RGBA")
    fills = {"Canada": (196, 54, 46), "United States of America": (52, 88, 156), "Mexico": (48, 50, 54),
             "Greenland": (48, 50, 54), "Cuba": (48, 50, 54)}
    alpha = {"Canada": a_ca, "United States of America": a_us}
    for name, rings in countries().items():
        col = fills[name]
        al = alpha.get(name, 0.6)
        for outer, xy in rings:
            pts = scr(xy)
            if len(pts) > 2:
                d.polygon(pts, fill=(*col, int(255 * al)) if outer else (*bg, 255))
    # lakes cut out of the land, islands in them kept: a mask, outer rings filled, inner rings cleared
    mask = Image.new("L", size, 0)
    dm = ImageDraw.Draw(mask)
    for rings in lakes():
        for outer, xy in rings:
            pts = scr(xy)
            if len(pts) > 2:
                dm.polygon(pts, fill=255 if outer else 0)
    im.paste(Image.new("RGB", size, bg), (0, 0), mask)
    d = ImageDraw.Draw(im, "RGBA")
    if prov > 0:
        for admin, name, rings in provinces():
            for outer, xy in rings:
                pts = scr(xy)
                if len(pts) > 2:
                    d.line(pts + [pts[0]], fill=(255, 255, 255, int(70 * prov)), width=1)
    return im, (lambda lon, lat: scr([proj(lon, lat)])[0])


if __name__ == "__main__":
    fetch()
