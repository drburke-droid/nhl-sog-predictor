"""The fifth cut: a hard, fast open and a leaner middle (see film5.py).

    python assemble5.py            # out/camout5_film.mp4
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assemble4 as A4

A4.SECS = ["cold5", "lineup5", "race4", "why3", "cutwalls", "corners", "worn5", "side5", "winner2", "breaking5",
           "published5", "made4", "taper", "canada4", "verdict4"]
A4.FINAL = os.path.join(A4.OUT, "camout5_film.mp4")
A4.INTENSITY.update({"cold5": 3, "lineup5": 2, "worn5": 1.5, "side5": 2, "breaking5": 2, "published5": 1.5})
_sections = A4.sections


def sections():
    import film5
    S = _sections()
    S.update(film5.SECTIONS)
    return S


A4.sections = sections

if __name__ == "__main__":
    A4.main(*(int(a) for a in sys.argv[1:]))
