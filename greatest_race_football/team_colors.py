"""
Uniform colours for every pro football team since 1932, by era.

Teams are keyed by their name at the time ('Boston Redskins', 'Washington
Redskins', 'Washington Commanders'), which is what the history carries; a
franchise's names share its eras.  Each maps to a list of (first season, look);
the look in force is the last one whose first season is <= the season.

A look is
    jersey   the home jersey's body
    number   the numbers
    trim     the numbers' outline and the sleeve stripes
    pants
    helmet   the shell (leather before HARD_HELMET, painted or not)
    stripe   the helmet's centre stripe (None: a plain shell)
    socks
Colours are approximate period colours.  No logos: the figures carry colours
and numbers only.
"""

BLACK, WHITE, CREAM = "#16161a", "#f4f1ea", "#e9e2cf"
LEATHER = "#6b4a2b"
TAN_PANTS = "#cdbb94"            # canvas pants of the leather-helmet era
HARD_HELMET = 1950               # plastic helmets for everyone from about here


def L(jersey, number, trim, pants, helmet, stripe=None, socks=None):
    return dict(jersey=jersey, number=number, trim=trim, pants=pants, helmet=helmet, stripe=stripe,
                socks=socks or jersey)


BEARS = [(1932, L("#0b162a", WHITE, "#c83803", TAN_PANTS, "#0b162a")),
         (1950, L("#0b162a", WHITE, "#c83803", WHITE, "#0b162a", socks="#0b162a"))]
PACKERS = [(1932, L("#1d2b4f", "#e1a52a", "#e1a52a", TAN_PANTS, LEATHER)),
           (1950, L("#1f4a2c", "#e1a52a", WHITE, "#e1a52a", "#1f4a2c")),
           (1959, L("#203731", WHITE, "#ffb612", "#ffb612", "#ffb612", stripe="#203731"))]
GIANTS = [(1932, L("#14307a", WHITE, "#b31b2c", TAN_PANTS, LEATHER)),
          (1950, L("#0b2265", WHITE, "#a71930", "#b0b7bc", "#0b2265")),
          (1975, L("#0b2265", WHITE, "#a71930", WHITE, "#0b2265", stripe="#a71930"))]
REDSKINS = [(1932, L("#5a1414", "#ffb612", "#ffb612", TAN_PANTS, LEATHER)),
            (1950, L("#5a1414", WHITE, "#ffb612", "#ffb612", "#5a1414", stripe="#ffb612"))]
EAGLES = [(1933, L("#3366b3", "#f2c230", "#f2c230", TAN_PANTS, LEATHER)),
          (1941, L("#0a7a3c", WHITE, "#b0b7bc", TAN_PANTS, "#0a7a3c")),
          (1950, L("#0a7a3c", WHITE, "#b0b7bc", WHITE, "#0a7a3c", stripe=WHITE)),
          (1996, L("#004c54", WHITE, "#a5acaf", WHITE, "#004c54", stripe="#a5acaf"))]
STEELERS = [(1933, L("#101820", "#ffb612", "#ffb612", TAN_PANTS, LEATHER)),
            (1950, L("#101820", "#ffb612", "#ffb612", "#ffb612", "#101820", stripe="#ffb612")),
            (1962, L("#101820", "#ffb612", "#ffb612", "#ffb612", "#101820"))]
LIONS = [(1934, L("#0076b6", WHITE, "#b0b7bc", TAN_PANTS, LEATHER)),
         (1950, L("#0076b6", WHITE, "#b0b7bc", "#b0b7bc", "#b0b7bc", stripe="#0076b6"))]
CARDINALS = [(1932, L("#9b2743", WHITE, BLACK, TAN_PANTS, LEATHER)),
             (1950, L("#9b2743", WHITE, BLACK, WHITE, "#9b2743")),
             (1960, L("#9b2743", WHITE, BLACK, WHITE, WHITE, stripe="#9b2743"))]
RAMS = [(1937, L("#b81d24", WHITE, BLACK, TAN_PANTS, LEATHER)),
        (1946, L("#13317a", WHITE, "#d6a32b", "#d6a32b", "#13317a", stripe="#d6a32b")),
        (1973, L("#003594", "#ffd100", "#ffd100", "#ffd100", "#003594", stripe="#ffd100")),
        (2000, L("#002244", WHITE, "#b3995d", "#b3995d", "#002244", stripe="#b3995d")),
        (2020, L("#003594", WHITE, "#ffa300", WHITE, "#003594", stripe="#ffd100"))]
BROWNS = [(1950, L("#311d00", WHITE, "#ff3c00", WHITE, "#ff3c00", stripe="#311d00"))]
COLTS = [(1953, L("#002c5f", WHITE, WHITE, WHITE, WHITE, stripe="#002c5f"))]
NINERS = [(1950, L("#aa0000", WHITE, "#b3995d", "#c9c4b4", "#c9c4b4")),
          (1964, L("#aa0000", WHITE, BLACK, "#b3995d", "#b3995d", stripe="#aa0000"))]
COWBOYS = [(1960, L(WHITE, "#003594", "#041e42", "#869397", "#b0b7bc", stripe="#003594"))]
VIKINGS = [(1961, L("#4f2683", WHITE, "#ffc62f", WHITE, "#4f2683", stripe=WHITE))]
FALCONS = [(1966, L("#a71930", WHITE, BLACK, WHITE, "#a71930", stripe=BLACK)),
           (1990, L("#101820", WHITE, "#a71930", WHITE, "#101820", stripe="#a71930"))]
SAINTS = [(1967, L("#101820", "#d3bc8d", "#d3bc8d", "#d3bc8d", "#d3bc8d", stripe=BLACK))]
DOLPHINS = [(1966, L("#008e97", WHITE, "#fc4c02", WHITE, WHITE, stripe="#008e97"))]
BILLS = [(1960, L("#0076b6", WHITE, "#b0b7bc", "#b0b7bc", "#b0b7bc")),
         (1962, L("#00338d", WHITE, "#c60c30", WHITE, WHITE, stripe="#c60c30")),
         (1984, L("#00338d", WHITE, "#c60c30", WHITE, "#c60c30", stripe="#00338d")),
         (2002, L("#0d254c", WHITE, "#c60c30", WHITE, "#0d254c", stripe="#c60c30")),
         (2011, L("#00338d", WHITE, "#c60c30", WHITE, WHITE, stripe="#c60c30"))]
PATRIOTS = [(1960, L("#c60c30", WHITE, "#002244", WHITE, WHITE, stripe="#002244")),
            (1993, L("#002244", WHITE, "#c60c30", "#b0b7bc", "#b0b7bc", stripe="#002244"))]
JETS = [(1960, L("#1f2a44", "#d6a32b", "#d6a32b", "#d6a32b", "#1f2a44")),          # the New York Titans
        (1963, L("#125740", WHITE, WHITE, WHITE, "#125740", stripe=WHITE))]
OILERS = [(1960, L("#6cace4", WHITE, "#c8102e", WHITE, "#6cace4", stripe="#c8102e")),
          (1975, L("#6cace4", WHITE, "#c8102e", WHITE, WHITE, stripe="#c8102e")),
          (1999, L("#0c2340", WHITE, "#4b92db", WHITE, "#0c2340", stripe="#4b92db"))]   # Tennessee Titans
CHARGERS = [(1960, L("#0080c6", WHITE, "#ffc20e", WHITE, WHITE, stripe="#ffc20e")),
            (1974, L("#13317a", WHITE, "#ffc20e", WHITE, WHITE, stripe="#ffc20e")),
            (1985, L("#002a5e", WHITE, "#ffc20e", WHITE, "#002a5e", stripe="#ffc20e")),
            (2007, L("#002a5e", WHITE, "#ffc20e", WHITE, WHITE, stripe="#ffc20e")),
            (2019, L("#0080c6", WHITE, "#ffc20e", WHITE, WHITE, stripe="#ffc20e"))]
RAIDERS = [(1960, L(BLACK, "#d6a32b", "#d6a32b", "#d6a32b", BLACK)),
           (1963, L(BLACK, WHITE, "#a5acaf", "#a5acaf", "#a5acaf", stripe=BLACK))]
BRONCOS = [(1960, L("#7a5230", "#e0b43c", "#e0b43c", "#e0b43c", "#7a5230")),
           (1962, L("#fb4f14", "#0a2343", WHITE, WHITE, "#fb4f14", stripe="#0a2343")),
           (1968, L("#fb4f14", "#0a2343", WHITE, WHITE, "#0a2343", stripe="#fb4f14")),
           (1997, L("#002244", WHITE, "#fb4f14", WHITE, "#002244", stripe="#fb4f14")),
           (2012, L("#fb4f14", WHITE, "#002244", WHITE, "#002244", stripe="#fb4f14"))]
CHIEFS = [(1960, L("#e31837", WHITE, "#ffb81c", WHITE, "#e31837", stripe=WHITE))]       # Dallas Texans to KC
BENGALS = [(1968, L(BLACK, WHITE, "#fb4f14", WHITE, "#fb4f14", stripe=BLACK))]
SEAHAWKS = [(1976, L("#0b2265", WHITE, "#69be28", "#b0b7bc", "#b0b7bc", stripe="#0b2265")),
            (2002, L("#002244", WHITE, "#69be28", WHITE, "#4c6c8f", stripe="#002244")),
            (2012, L("#002244", WHITE, "#69be28", WHITE, "#002244", stripe="#69be28"))]
BUCS = [(1976, L("#f28c28", WHITE, "#c8102e", WHITE, WHITE, stripe="#c8102e")),
        (1997, L("#d50a0a", WHITE, "#34302b", "#5a5a5a", "#5a5a5a", stripe="#d50a0a"))]
JAGUARS = [(1995, L("#006778", WHITE, "#d7a22a", WHITE, BLACK, stripe="#006778"))]
PANTHERS = [(1995, L(BLACK, WHITE, "#0085ca", "#bfc0bf", "#bfc0bf", stripe="#0085ca"))]
RAVENS = [(1996, L("#241773", WHITE, BLACK, WHITE, BLACK, stripe="#241773"))]
TEXANS = [(2002, L("#03202f", WHITE, "#a71930", WHITE, "#03202f", stripe="#a71930"))]

TEAMS = {
    "Chicago Bears": BEARS, "Green Bay Packers": PACKERS, "New York Giants": GIANTS,
    "Boston Braves": REDSKINS, "Boston Redskins": REDSKINS, "Washington Redskins": REDSKINS,
    "Washington Football Team": REDSKINS, "Washington Commanders": REDSKINS,
    "Philadelphia Eagles": EAGLES, "Pittsburgh Pirates": STEELERS, "Pittsburgh Steelers": STEELERS,
    "Portsmouth Spartans": [(1930, L("#4b2e83", "#e1a52a", "#e1a52a", TAN_PANTS, LEATHER))],
    "Detroit Lions": LIONS,
    "Chicago Cardinals": CARDINALS, "St. Louis Cardinals": CARDINALS, "Phoenix Cardinals": CARDINALS,
    "Arizona Cardinals": CARDINALS,
    "Cleveland Rams": RAMS, "Los Angeles Rams": RAMS, "St. Louis Rams": RAMS,
    "Cleveland Browns": BROWNS, "Baltimore Colts": [(1950, L("#1f5a37", WHITE, "#b0b7bc", "#b0b7bc", "#1f5a37"))] + COLTS,
    "Indianapolis Colts": COLTS, "San Francisco 49ers": NINERS, "Dallas Cowboys": COWBOYS,
    "Minnesota Vikings": VIKINGS, "Atlanta Falcons": FALCONS, "New Orleans Saints": SAINTS,
    "Miami Dolphins": DOLPHINS, "Buffalo Bills": BILLS, "Boston Patriots": PATRIOTS,
    "New England Patriots": PATRIOTS, "New York Titans": JETS, "New York Jets": JETS,
    "Houston Oilers": OILERS, "Tennessee Oilers": OILERS, "Tennessee Titans": OILERS,
    "Los Angeles Chargers": CHARGERS, "San Diego Chargers": CHARGERS,
    "Oakland Raiders": RAIDERS, "Los Angeles Raiders": RAIDERS, "Las Vegas Raiders": RAIDERS,
    "Denver Broncos": BRONCOS, "Kansas City Chiefs": CHIEFS,
    "Dallas Texans": [(1952, L("#1d3f8c", WHITE, WHITE, WHITE, "#1d3f8c"))] + CHIEFS,
    "Cincinnati Bengals": BENGALS, "Seattle Seahawks": SEAHAWKS, "Tampa Bay Buccaneers": BUCS,
    "Jacksonville Jaguars": JAGUARS, "Carolina Panthers": PANTHERS, "Baltimore Ravens": RAVENS,
    "Houston Texans": TEXANS,
    # the short-lived
    "Staten Island Stapletons": [(1929, L("#7a1f2b", WHITE, WHITE, TAN_PANTS, LEATHER))],
    "Brooklyn Dodgers": [(1930, L("#1f6f3f", WHITE, "#b0b7bc", TAN_PANTS, LEATHER))],
    "Brooklyn Tigers": [(1944, L("#1f6f3f", WHITE, "#b0b7bc", TAN_PANTS, LEATHER))],
    "Cincinnati Reds": [(1933, L("#c8102e", WHITE, WHITE, TAN_PANTS, LEATHER))],
    "St. Louis Gunners": [(1934, L("#c8102e", WHITE, "#1d2b4f", TAN_PANTS, LEATHER))],
    "Boston Yanks": [(1944, L("#1d3f8c", WHITE, "#c8102e", TAN_PANTS, LEATHER))],
    "New York Bulldogs": [(1949, L("#1d3f8c", WHITE, "#b0b7bc", TAN_PANTS, LEATHER))],
    "New York Yanks": [(1950, L("#1d3f8c", WHITE, "#b0b7bc", WHITE, "#1d3f8c"))],
}

ABBR = {
    "Chicago Bears": "CHI", "Green Bay Packers": "GB", "New York Giants": "NYG", "Boston Braves": "BOS",
    "Boston Redskins": "BOS", "Washington Redskins": "WAS", "Washington Football Team": "WAS",
    "Washington Commanders": "WAS", "Philadelphia Eagles": "PHI", "Pittsburgh Pirates": "PIT",
    "Pittsburgh Steelers": "PIT", "Portsmouth Spartans": "POR", "Detroit Lions": "DET",
    "Chicago Cardinals": "CHI", "St. Louis Cardinals": "STL", "Phoenix Cardinals": "PHX",
    "Arizona Cardinals": "ARI", "Cleveland Rams": "CLE", "Los Angeles Rams": "LA", "St. Louis Rams": "STL",
    "Cleveland Browns": "CLE", "Baltimore Colts": "BAL", "Indianapolis Colts": "IND",
    "San Francisco 49ers": "SF", "Dallas Cowboys": "DAL", "Minnesota Vikings": "MIN", "Atlanta Falcons": "ATL",
    "New Orleans Saints": "NO", "Miami Dolphins": "MIA", "Buffalo Bills": "BUF", "Boston Patriots": "BOS",
    "New England Patriots": "NE", "New York Titans": "NY", "New York Jets": "NYJ", "Houston Oilers": "HOU",
    "Tennessee Oilers": "TEN", "Tennessee Titans": "TEN", "Los Angeles Chargers": "LAC",
    "San Diego Chargers": "SD", "Oakland Raiders": "OAK", "Los Angeles Raiders": "LA", "Las Vegas Raiders": "LV",
    "Denver Broncos": "DEN", "Kansas City Chiefs": "KC", "Dallas Texans": "DAL", "Cincinnati Bengals": "CIN",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Jacksonville Jaguars": "JAX",
    "Carolina Panthers": "CAR", "Baltimore Ravens": "BAL", "Houston Texans": "HOU",
    "Staten Island Stapletons": "SI", "Brooklyn Dodgers": "BKN", "Brooklyn Tigers": "BKN",
    "Cincinnati Reds": "CIN", "St. Louis Gunners": "STL", "Boston Yanks": "BOS", "New York Bulldogs": "NY",
    "New York Yanks": "NY",
}

NICK = {name: name.split()[-1].upper() for name in TEAMS}     # 'PACKERS', for the base plate


def _eras(team: str):
    if team in TEAMS:
        return TEAMS[team]
    # an unknown team: a plain, made-up look from its name
    h = sum(map(ord, team))
    return [(1900, L(["#7a1f2b", "#1d3f8c", "#1f6f3f", "#4b2e83", "#5c3317"][h % 5], WHITE, WHITE, TAN_PANTS, LEATHER))]


def look(team: str, season: int) -> dict:
    eras = _eras(team)
    chosen = eras[0][1]
    for first, lk in eras:
        if first <= season:
            chosen = lk
    out = dict(chosen)
    if season < HARD_HELMET:
        out["leather"] = True
    out["abbr"] = ABBR.get(team, "".join(w[0] for w in team.split()[:-1]).upper()[:3])
    out["nick"] = NICK.get(team, team.split()[-1].upper())
    return out


def look_id(team: str, season: int) -> str:
    """Names the uniform era: 'Green_Bay_Packers_1959'.  Prints are made once per look.
    The leather and plastic helmet eras of the same colours are separate looks."""
    eras = _eras(team)
    first = eras[0][0]
    for f, _ in eras:
        if f <= season:
            first = f
    tag = "L" if season < HARD_HELMET else ""
    return f"{team.replace(' ', '_').replace('.', '')}_{first}{tag}"


def hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def hex_linear(h: str) -> tuple:
    """sRGB hex to linear RGB floats, for Blender colour inputs."""
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(lin(c) for c in hex_rgb(h))
