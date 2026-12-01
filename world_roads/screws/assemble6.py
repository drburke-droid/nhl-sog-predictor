"""The sixth cut: a mystery in chapters (see film6.py).

    python assemble6.py            # out/camout6_film.mp4
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assemble4 as A4

A4.SECS = ["open6", "others6", "shelf6", "mystery6",
           "ask_perf", "why6", "cutwalls6", "race6", "side6", "rank6", "ruled_perf",
           "ask_dur", "durable6", "ruled_dur",
           "ask_cost", "cost6", "ruled_cost",
           "ask_make", "made6", "taper6", "ruled_make",
           "ask_hist", "canada6", "solved",
           "ask_torx", "torx6", "verdict6"]
A4.FINAL = os.path.join(A4.OUT, "camout6_film.mp4")
A4.INTENSITY.update({"open6": 2.5, "others6": 2, "shelf6": 1.5, "mystery6": 2, "why6": 1, "race6": 3, "side5": 2,
                     "rank6": 1.5, "durable6": 1.5, "cost6": 1.5, "made6": 1, "canada6": 1.5, "torx6": 2, "verdict4": 2,
                     "cutwalls6": 1.5, "side6": 2, "taper6": 1, "verdict6": 2})
for _s in A4.SECS:
    if _s.startswith(("ask_", "ruled_")) or _s == "solved":
        A4.INTENSITY[_s] = 2.5
_sections = A4.sections


def sections():
    import film5, film6
    S = _sections()
    S.update(film5.SECTIONS)
    S.update(film6.SECTIONS)
    return S


A4.sections = sections

if __name__ == "__main__":
    A4.main(*(int(a) for a in sys.argv[1:]))
