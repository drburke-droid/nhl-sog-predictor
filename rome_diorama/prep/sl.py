from math import *
LATC, LONC, KX, KY = 41.8905, 12.485, 82866, 111132
ST = {'huts': ('r', 41.8889, 12.4848, 70, 55, 25), 'jupiter': ('r', 41.8924, 12.4817, 72, 84, 160), 'forum': ('r', 41.892, 12.486, 290, 112, 122), 'pompey': ('r', 41.8953, 12.4747, 380, 158, 95), 'caesar': ('r', 41.89372, 12.48525, 180, 78, 132), 'mausoleum': ('c', 41.90602, 12.47643, 52), 'pantheon': ('r', 41.8987, 12.4768, 100, 64, 176), 'golden': ('r', 41.8924, 12.4963, 250, 95, 80), 'colosseum': ('r', 41.89027, 12.49235, 212, 182, 80), 'stadium': ('r', 41.8989, 12.4731, 290, 112, 177), 'trajan': ('r', 41.89541, 12.48510, 188, 144, 143), 'hadrian': ('r', 41.9031, 12.4663, 104, 104, 0), 'circus': ('r', 41.88589, 12.4858, 615, 156, 126), 'caracalla': ('r', 41.87889, 12.4924, 336, 328, 134), 'stpeter': ('r', 41.9021, 12.4539, 320, 138, 89), 'piazza': ('r', 41.90223, 12.45765, 250, 240, 90), 'vittoriano': ('r', 41.89464, 12.483, 150, 150, 168), 'campidoglio': ('r', 41.8933, 12.48297, 80, 78, 122), 'synagogue': ('r', 41.89195, 12.478, 50, 44, 113), 'sistine': ('r', 41.90293, 12.4544, 50, 24, 89)}
def XY(la, lo): return ((lo - LONC) * KX, (la - LATC) * KY)
def SL(st, la, lo):
    s = ST[st]; cx, cy = XY(s[1], s[2]); x, y = XY(la, lo); dx, dy = x - cx, y - cy
    a = radians(90 - s[5]); return (round(dx * cos(a) + dy * sin(a), 1), round(-dx * sin(a) + dy * cos(a), 1))
import sys
for q in sys.argv[1:]:
    st, la, lo = q.split(','); print(q, SL(st, float(la), float(lo)))
