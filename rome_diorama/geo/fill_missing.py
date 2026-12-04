import os, math, time, subprocess
exec(open('fetch_tiles.py').read().split("print(len(tiles)")[0])
def have(la, lo, s): 
    fn = 'osm/t_%.4f_%.4f_%.4f.osm' % (la, lo, s); return os.path.exists(fn) and os.path.getsize(fn) > 1000
miss = []
for la, lo in sorted(tiles):
    if have(la, lo, S): continue
    h = S/2
    for da in (0, h):
        for do in (0, h):
            if not have(round(la+da,5), round(lo+do,5), h): miss.append((round(la+da,5), round(lo+do,5), h))
print('missing', miss)
for la, lo, s in miss:
    for attempt in range(6):
        fn = 'osm/t_%.4f_%.4f_%.4f.osm' % (la, lo, s)
        u = 'https://api.openstreetmap.org/api/0.6/map?bbox=%.5f,%.5f,%.5f,%.5f' % (lo, la, lo + s, la + s)
        r = subprocess.run(['curl','-s','--max-time','120','-A','diorama-geo-prep/1.0','-w','%{http_code}','-o',fn,u],capture_output=True,text=True)
        if r.stdout.strip() == '200': print('ok', la, lo, s); break
        print('retry', la, lo, r.stdout.strip()); os.path.exists(fn) and os.remove(fn); time.sleep(40)
    time.sleep(15)
