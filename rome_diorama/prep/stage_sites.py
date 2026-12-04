"""Trap doors: footprints of the set pieces that come up through the board (shapes as in sites.py)."""
STAGES = {
    'huts':       ('r', 41.8889, 12.4848, 70, 55, 25),
    'jupiter':    ('r', 41.8924, 12.4817, 72, 84, 160),
    'forum':      ('r', 41.8920, 12.4860, 290, 112, 122),
    'pompey':     ('r', 41.8953, 12.4747, 380, 158, 95),
    'caesar':     ('r', 41.89372, 12.48525, 180, 78, 132),
    'mausoleum':  ('c', 41.90602, 12.47643, 52),
    'pantheon':   ('r', 41.8987, 12.4768, 100, 64, 176),
    'golden':     ('r', 41.8924, 12.4963, 250, 95, 80),
    'colosseum':  ('r', 41.89027, 12.49235, 212, 182, 80),
    'stadium':    ('r', 41.8989, 12.4731, 290, 112, 177),
    'trajan':     ('r', 41.89541, 12.48510, 188, 144, 143),
    'hadrian':    ('r', 41.9031, 12.4663, 104, 104, 0),
    'circus':     ('r', 41.88589, 12.4858, 615, 156, 126),
    'caracalla':  ('r', 41.87889, 12.4924, 336, 328, 134),
    'stpeter':    ('r', 41.9021, 12.4539, 320, 138, 89),
    'piazza':     ('r', 41.90223, 12.45765, 250, 250, 90),
    'vittoriano': ('r', 41.89464, 12.48300, 150, 150, 168),
    'campidoglio':('r', 41.8933, 12.48297, 80, 78, 122),
    'synagogue':  ('r', 41.89195, 12.47800, 50, 44, 113),
    'sistine':    ('r', 41.90293, 12.45440, 50, 24, 89),
}
# which level the lift platform stops at: 'lo' (the valley floor round it), 'hi' (a hilltop), 'c' (the centre)
PAD = {'huts': 'hi', 'jupiter': 'hi', 'campidoglio': 'hi', 'golden': 'c', 'stpeter': 'c', 'piazza': 'lo', 'hadrian': 'hi'}
