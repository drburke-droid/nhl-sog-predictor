# ---------------------------------------------------------------- GEOGRAPHY
# A local tangent plane centred on the board: x east, y north, in real metres. The board's model centre is the
# world origin; z = 0 is the top of the base board (the river bed), and the contour plates stack on it.
LATC, LONC = 41.8905, 12.485
KX = cos(radians(LATC)) * 111319.5
KY = 111132.0
MAP_CENTRE = (0.0, 0.0)

def XY(lat, lon):
    """lat/lon -> real metres from the board centre"""
    return (lon - LONC) * KX, (lat - LATC) * KY

def city_xy(lat, lon):
    """lat/lon -> board-centred kilometres"""
    x, y = XY(lat, lon)
    return x / 1000.0, y / 1000.0

def G(lat, lon, z=0.0):
    x, y = XY(lat, lon)
    return Vector((x * K, y * K, z))

def GZ(lat, lon, dz=0.0):
    """a point on the land surface (on top of the contour plates)"""
    p = G(lat, lon)
    p.z = land_z(p.x, p.y) + dz
    return p

def M(x, y, z=0.0):           # real metres from the board centre -> model
    return Vector((x * K, y * K, z))

def CM(x, y, z=0.0):          # board kilometres -> model
    return Vector((x * KM, y * KM, z))

def Hm(m):                    # real height metres of a set piece -> model
    return m * VSET * VX

