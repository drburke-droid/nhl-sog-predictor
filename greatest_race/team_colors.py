"""
Jersey colours for every franchise abbreviation in the stats API, by era.

Each team maps to a list of (first season, look); the look in force for a
season is the last one whose first season is <= that season.  A look is
    jersey   body of the sweater
    stripe   sleeve and hem stripes, the chest number
    trim     the thin stripe either side, the number's outline
    pants    breezers
    city     the name printed on the figure's base plate
Colours are approximate period colours.  No logos: the figures carry
colours and numbers only.
"""

BLACK, WHITE = "#16161a", "#f4f1ea"

TEAMS = {
    # ---- the first era ----
    "MWN": [(1917, dict(jersey="#c8102e", stripe=WHITE, trim="#c8102e", pants=BLACK, city="WANDERERS"))],
    "SEN": [(1917, dict(jersey=BLACK, stripe="#c8102e", trim=WHITE, pants=BLACK, city="OTTAWA"))],
    "SLE": [(1934, dict(jersey=BLACK, stripe="#c8102e", trim=WHITE, pants=BLACK, city="ST. LOUIS"))],
    "TAN": [(1917, dict(jersey="#1d3f8c", stripe=WHITE, trim="#1d3f8c", pants=BLACK, city="TORONTO"))],
    "TSP": [(1917, dict(jersey="#1b7a3e", stripe=WHITE, trim="#1b7a3e", pants=BLACK, city="ST. PATS"))],
    "QBD": [(1917, dict(jersey="#1c3f94", stripe=WHITE, trim="#1c3f94", pants=BLACK, city="QUEBEC"))],
    "HAM": [(1917, dict(jersey=BLACK, stripe="#f2b51c", trim=BLACK, pants=BLACK, city="HAMILTON"))],
    "MMR": [(1924, dict(jersey="#7a1f35", stripe=WHITE, trim="#7a1f35", pants=BLACK, city="MAROONS"))],
    "PIR": [(1925, dict(jersey=BLACK, stripe="#f2b51c", trim=BLACK, pants=BLACK, city="PITTSBURGH"))],
    "QUA": [(1930, dict(jersey="#f47a38", stripe=BLACK, trim=WHITE, pants=BLACK, city="PHILADELPHIA"))],
    "NYA": [(1925, dict(jersey="#1f3f99", stripe="#ce1126", trim=WHITE, pants="#1f3f99", city="AMERICANS"))],
    "BRK": [(1941, dict(jersey="#1f3f99", stripe="#ce1126", trim=WHITE, pants="#1f3f99", city="BROOKLYN"))],
    "DCG": [(1926, dict(jersey="#ce1126", stripe=WHITE, trim="#ce1126", pants=BLACK, city="DETROIT"))],
    "DFL": [(1930, dict(jersey="#ce1126", stripe=WHITE, trim="#ce1126", pants=BLACK, city="DETROIT"))],

    # ---- the Original Six ----
    "MTL": [(1917, dict(jersey="#b01e2d", stripe="#1d2a6b", trim=WHITE, pants="#1d2a6b", city="MONTREAL"))],
    "TOR": [(1927, dict(jersey="#13357a", stripe=WHITE, trim="#13357a", pants="#13357a", city="TORONTO"))],
    "BOS": [(1924, dict(jersey="#5c3317", stripe="#f2b51c", trim=WHITE, pants="#5c3317", city="BOSTON")),
            (1934, dict(jersey=BLACK, stripe="#f2b51c", trim=WHITE, pants=BLACK, city="BOSTON"))],
    "NYR": [(1926, dict(jersey="#1d48a8", stripe="#ce1126", trim=WHITE, pants="#1d48a8", city="NEW YORK"))],
    "CHI": [(1926, dict(jersey="#cf0a2c", stripe=BLACK, trim=WHITE, pants=BLACK, city="CHICAGO"))],
    "DET": [(1932, dict(jersey="#ce1126", stripe=WHITE, trim="#ce1126", pants=BLACK, city="DETROIT"))],

    # ---- expansion, 1967 on ----
    "PHI": [(1967, dict(jersey="#f74902", stripe=BLACK, trim=WHITE, pants=BLACK, city="PHILADELPHIA"))],
    "PIT": [(1967, dict(jersey="#5d8fcf", stripe="#0b1f4f", trim=WHITE, pants="#0b1f4f", city="PITTSBURGH")),
            (1979, dict(jersey=BLACK, stripe="#fcb514", trim=WHITE, pants=BLACK, city="PITTSBURGH")),
            (2002, dict(jersey=BLACK, stripe="#c4b07a", trim=WHITE, pants=BLACK, city="PITTSBURGH")),   # Vegas gold
            (2016, dict(jersey=BLACK, stripe="#fcb514", trim=WHITE, pants=BLACK, city="PITTSBURGH"))],
    "LAK": [(1967, dict(jersey="#4b2483", stripe="#ffc72c", trim=WHITE, pants="#4b2483", city="LOS ANGELES")),
            (1988, dict(jersey=BLACK, stripe="#a2aaad", trim=WHITE, pants=BLACK, city="LOS ANGELES"))],
    "STL": [(1967, dict(jersey="#0d3b8c", stripe="#fcb514", trim=WHITE, pants="#0d3b8c", city="ST. LOUIS"))],
    "MNS": [(1967, dict(jersey="#007a33", stripe="#ffc72c", trim=WHITE, pants=BLACK, city="MINNESOTA"))],
    "OAK": [(1967, dict(jersey="#006241", stripe="#f0b323", trim=WHITE, pants="#006241", city="OAKLAND"))],
    "CGS": [(1970, dict(jersey="#006241", stripe="#f0b323", trim=WHITE, pants="#006241", city="CALIFORNIA"))],
    "CLE": [(1976, dict(jersey="#cc0000", stripe=BLACK, trim=WHITE, pants=BLACK, city="CLEVELAND"))],
    "BUF": [(1970, dict(jersey="#003087", stripe="#ffb81c", trim=WHITE, pants="#003087", city="BUFFALO")),
            (1996, dict(jersey=BLACK, stripe="#c8102e", trim=WHITE, pants=BLACK, city="BUFFALO")),
            (2006, dict(jersey="#041e42", stripe="#ffb81c", trim=WHITE, pants="#041e42", city="BUFFALO")),
            (2010, dict(jersey="#003087", stripe="#ffb81c", trim=WHITE, pants="#003087", city="BUFFALO"))],
    "VAN": [(1970, dict(jersey="#00205b", stripe="#00843d", trim=WHITE, pants="#00205b", city="VANCOUVER")),
            (1978, dict(jersey=BLACK, stripe="#f2a900", trim="#e03a3e", pants=BLACK, city="VANCOUVER")),
            (1997, dict(jersey="#071d49", stripe="#7a2630", trim=WHITE, pants="#071d49", city="VANCOUVER")),
            (2007, dict(jersey="#00205b", stripe="#00843d", trim=WHITE, pants="#00205b", city="VANCOUVER"))],
    "NYI": [(1972, dict(jersey="#00539b", stripe="#f47d30", trim=WHITE, pants="#00539b", city="NEW YORK"))],
    "AFM": [(1972, dict(jersey="#c8102e", stripe="#f1be48", trim=WHITE, pants=BLACK, city="ATLANTA"))],
    "KCS": [(1974, dict(jersey="#003da5", stripe="#d50032", trim="#ffd100", pants="#003da5", city="KANSAS CITY"))],
    "CLR": [(1976, dict(jersey="#003da5", stripe="#d50032", trim="#ffd100", pants="#003da5", city="COLORADO"))],
    "WSH": [(1974, dict(jersey="#c8102e", stripe="#041e42", trim=WHITE, pants="#041e42", city="WASHINGTON")),
            (1995, dict(jersey="#041e42", stripe="#a3865a", trim=BLACK, pants=BLACK, city="WASHINGTON")),  # bronze
            (2007, dict(jersey="#c8102e", stripe="#041e42", trim=WHITE, pants="#041e42", city="WASHINGTON"))],
    "NJD": [(1982, dict(jersey="#ce1126", stripe="#006341", trim=WHITE, pants="#006341", city="NEW JERSEY")),
            (1992, dict(jersey="#ce1126", stripe=BLACK, trim=WHITE, pants=BLACK, city="NEW JERSEY"))],
    # royal blue and orange; the navy and copper of 1996; royal again at home from 2011 and
    # orange at home from 2017.  (They went back to royal at home in 2022; the film keeps the
    # modern Oilers, McDavid, Draisaitl and Bouchard, in the orange.)
    "EDM": [(1979, dict(jersey="#0039a6", stripe="#ea5a14", trim=WHITE, pants="#0039a6", city="EDMONTON")),
            (1996, dict(jersey="#041e42", stripe="#d9541e", trim=WHITE, pants="#041e42", city="EDMONTON")),
            (2011, dict(jersey="#0039a6", stripe="#ea5a14", trim=WHITE, pants="#0039a6", city="EDMONTON")),
            (2017, dict(jersey="#fc4c02", stripe="#041e42", trim=WHITE, pants="#041e42", city="EDMONTON"))],
    "HFD": [(1979, dict(jersey="#00843d", stripe="#00205b", trim=WHITE, pants="#00205b", city="HARTFORD"))],
    "QUE": [(1979, dict(jersey="#0055a5", stripe="#c8102e", trim=WHITE, pants="#0055a5", city="QUEBEC"))],
    "WIN": [(1979, dict(jersey="#0a4ea6", stripe="#c8102e", trim=WHITE, pants="#0a4ea6", city="WINNIPEG")),
            (1990, dict(jersey="#002e62", stripe="#c8102e", trim=WHITE, pants="#002e62", city="WINNIPEG"))],
    "CGY": [(1980, dict(jersey="#c8102e", stripe="#f1be48", trim=WHITE, pants=BLACK, city="CALGARY"))],
    "SJS": [(1991, dict(jersey="#006d75", stripe=BLACK, trim=WHITE, pants=BLACK, city="SAN JOSE"))],
    "OTT": [(1992, dict(jersey=BLACK, stripe="#c8102e", trim="#c69214", pants=BLACK, city="OTTAWA"))],
    "TBL": [(1992, dict(jersey="#002868", stripe=WHITE, trim=BLACK, pants="#002868", city="TAMPA BAY"))],
    "ANA": [(1993, dict(jersey="#4f2d7f", stripe="#00857c", trim=WHITE, pants="#4f2d7f", city="ANAHEIM")),
            (2006, dict(jersey=BLACK, stripe="#f47a38", trim="#b9975b", pants=BLACK, city="ANAHEIM"))],
    "FLA": [(1993, dict(jersey="#c8102e", stripe="#041e42", trim="#b9975b", pants="#041e42", city="FLORIDA"))],
    "DAL": [(1993, dict(jersey="#006847", stripe=BLACK, trim="#b9975b", pants=BLACK, city="DALLAS"))],
    "COL": [(1995, dict(jersey="#6f263d", stripe="#236192", trim=WHITE, pants="#236192", city="COLORADO"))],
    "PHX": [(1996, dict(jersey="#8c2633", stripe="#e2d6b5", trim=BLACK, pants=BLACK, city="PHOENIX"))],
    "ARI": [(2014, dict(jersey="#8c2633", stripe="#e2d6b5", trim=BLACK, pants=BLACK, city="ARIZONA"))],
    "CAR": [(1997, dict(jersey="#cc0000", stripe=BLACK, trim=WHITE, pants=BLACK, city="CAROLINA"))],
    "NSH": [(1998, dict(jersey="#ffb81c", stripe="#041e42", trim=WHITE, pants="#041e42", city="NASHVILLE"))],
    "ATL": [(1999, dict(jersey="#041e42", stripe="#5c88da", trim="#b9975b", pants="#041e42", city="ATLANTA"))],
    "CBJ": [(2000, dict(jersey="#002654", stripe="#ce1126", trim=WHITE, pants="#002654", city="COLUMBUS"))],
    "MIN": [(2000, dict(jersey="#154734", stripe="#a6192e", trim="#ddcba4", pants="#154734", city="MINNESOTA"))],
    "WPG": [(2011, dict(jersey="#041e42", stripe="#004c97", trim=WHITE, pants="#041e42", city="WINNIPEG"))],
    "VGK": [(2017, dict(jersey="#333f42", stripe="#b4975a", trim=WHITE, pants=BLACK, city="VEGAS"))],
    "SEA": [(2021, dict(jersey="#001628", stripe="#99d9d9", trim="#e9072b", pants="#001628", city="SEATTLE"))],
    "UTA": [(2024, dict(jersey="#6cace4", stripe=BLACK, trim=WHITE, pants=BLACK, city="UTAH"))],
}


# the number a player wore for a team, where it is not the one the NHL gives him (his last):
# Esposito wore 7 in Boston and Coffey 7 in Edmonton before both took 77; Turgeon wore 77
# everywhere but Colorado, where it was retired for Bourque and he took 87
SWEATER = {(8446722, "BOS"): 7, (8446117, "EDM"): 7,
           **{(8451991, t): 77 for t in ("BUF", "NYI", "MTL", "STL", "DAL")}}


def sweater(pid, team: str, number):
    """His number in this team's sweater."""
    return SWEATER.get((int(pid), team), number)


# a player who keeps one of his team's sweaters all his years there, whatever the team wore:
# (id, team) -> the season whose sweater he wears.  McDavid wears the Oilers' orange (from 2017)
# from his first season, 2015-16, which also keeps him apart from Gretzky in the same club's royal blue.
KEEP_LOOK = {(8478402, "EDM"): 2017}


def look_season(pid, team: str, season: int) -> int:
    """The season whose sweater he wears for this team in this season."""
    return KEEP_LOOK.get((int(pid), team), season)


def look(team: str, season: int) -> dict:
    eras = TEAMS[team]
    chosen = eras[0][1]
    for first, lk in eras:
        if first <= season:
            chosen = lk
    return chosen


def look_id(team: str, season: int) -> str:
    """Names the jersey era: 'EDM_2017'.  Textures are made once per look."""
    first = TEAMS[team][0][0]
    for f, _ in TEAMS[team]:
        if f <= season:
            first = f
    return f"{team}_{first}"


def hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def hex_linear(h: str) -> tuple:
    """sRGB hex to linear RGB floats, for Blender colour inputs."""
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(lin(c) for c in hex_rgb(h))
