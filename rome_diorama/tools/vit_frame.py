# quick check of where the Vittoriano and its name sit in frame for a crane end state (metres, heights x1.35)
import math, sys
def proj(T, d, az, el, lens, pts):
    a, e = math.radians(az), math.radians(el)
    D = d * 2800
    C = (T[0] + D*math.cos(e)*math.sin(a), T[1] - D*math.cos(e)*math.cos(a), T[2] + D*math.sin(e))
    f = [T[i]-C[i] for i in range(3)]; L = math.sqrt(sum(x*x for x in f)); f = [x/L for x in f]
    r = [f[1], -f[0], 0.0]; Lr = math.hypot(r[0], r[1]); r = [x/Lr for x in r]
    u = [r[1]*f[2]-r[2]*f[1], r[2]*f[0]-r[0]*f[2], r[0]*f[1]-r[1]*f[0]]
    s = lens/36.0; out = []
    for p in pts:
        dd = [p[i]-C[i] for i in range(3)]; z = sum(dd[i]*f[i] for i in range(3))
        out.append((round(sum(dd[i]*r[i] for i in range(3))/z*s, 2), round(sum(dd[i]*u[i] for i in range(3))/z*s, 2)))
    return out
import os
V = (0.0, 0.0); N = tuple(float(v) for v in os.environ.get("VN", "-152,81").split(","))
# name box: ~150 m x 22 m, baseline perpendicular to the camera direction at placement (camera from ~north)
name = [(N[0]+dx, N[1]+dy, 0) for dx in (-80, 80) for dy in (-12, 12)]
mon = [(V[0]+dx, V[1]+dy, z) for dx in (-75, 75) for dy in (-60, 60) for z in (0, 81)]
for args in [((-65,62,20), .20, 195, 40, 35), ((-80,62,20), .20, 195, 40, 35), ((-85,60,20), .21, 197, 40, 35), ((-90,55,20), .20, 192, 38, 35)]:
    T, d, az, el, lens = args
    pn = proj(T, d, az, el, lens, name); pm = proj(T, d, az, el, lens, mon)
    print(args, 'name X %.2f..%.2f Y %.2f..%.2f' % (min(p[0] for p in pn), max(p[0] for p in pn), min(p[1] for p in pn), max(p[1] for p in pn)),
          'mon X %.2f..%.2f Y %.2f..%.2f' % (min(p[0] for p in pm), max(p[0] for p in pm), min(p[1] for p in pm), max(p[1] for p in pm)))
