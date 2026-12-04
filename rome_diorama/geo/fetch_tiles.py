import os, time, subprocess, math
ranges = [(41.915, 41.925, 12.462, 12.475), (41.905, 41.915, 12.462, 12.478), (41.895, 41.905, 12.455, 12.478),
          (41.885, 41.895, 12.462, 12.484), (41.875, 41.885, 12.468, 12.482), (41.860, 41.875, 12.468, 12.484)]
S = 0.005
tiles = set()
for a0, a1, o0, o1 in ranges:
    la = math.floor(a0 / S) * S
    while la < a1 - 1e-9:
        lo = math.floor(o0 / S) * S
        while lo < o1 - 1e-9:
            tiles.add((round(la, 4), round(lo, 4))); lo += S
        la += S
print(len(tiles), 'tiles')
def get(la, lo, s):
    fn = 'osm/t_%.4f_%.4f_%.4f.osm' % (la, lo, s)
    if os.path.exists(fn) and os.path.getsize(fn) > 1000: return True
    u = 'https://api.openstreetmap.org/api/0.6/map?bbox=%.5f,%.5f,%.5f,%.5f' % (lo, la, lo + s, la + s)
    r = subprocess.run(['curl', '-s', '--max-time', '120', '-A', 'diorama-geo-prep/1.0', '-w', '%{http_code}', '-o', fn, u],
                       capture_output=True, text=True)
    code = r.stdout.strip()
    if code != '200':
        print('tile', la, lo, s, 'http', code, open(fn).read()[:100] if os.path.exists(fn) else '')
        if os.path.exists(fn): os.remove(fn)
        return False
    return True
for la, lo in sorted(tiles):
    if not get(la, lo, S):
        h = S / 2
        for da in (0, h):
            for do in (0, h):
                get(la + da, lo + do, h); time.sleep(4)
    time.sleep(4)
print('done')
