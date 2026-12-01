"""The sixth cut's narration script, timed to the assembled film, for a voice to be added later.

Each line starts at (section start + offset) and should finish before the next one. The lines follow the
on-screen captions, written to be spoken, at about 2.5 words a second.

    python narration6.py      # writes ../../videos/copy/camout6_NARRATION.md and out/narration6.json
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LINES = {
    "open6": [
        (0.4, "Two screws. Both sold at Home Depot."),
        (4.2, "In Canada, the screwdriver that fits one of them outsells every other kind, combined."),
        (8.4, "But cross the border, and the other one takes over."),
        (12.4, "Which is which?"),
        (14.8, "The square Robertson is Canada's. The Phillips cross is America's."),
        (17.2, "Every screw needs its matching screwdriver: a square screw, a square driver. "
               "So the screws a country buys and the screwdrivers it buys tell the same story."),
        (22.9, "Robertson: over half of Home Depot's screwdriver sales in Canada, under five percent in the US. "
               "Phillips flips it. Eleven times, each way."),
    ],
    "others6": [(0.3, "But those two aren't the only screws. Slotted, Pozidriv, hex and Torx each take a share, "
                      "and the split changes at the border.")],
    "shelf6": [(0.4, "Here's every wood screw on Home Depot's websites, by drive. Canada: eighty-two percent square. "
                     "The US: Phillips, with Torx close behind. Same store. Completely different shelves.")],
    "mystery6": [(0.2, "Why? What could split one hardware aisle in two?"),
                 (4.8, "We have four suspects. Performance. Durability. Cost. And ease of making.")],
    "ask_perf": [(0.3, "Suspect one: performance. Maybe one simply works better.")],
    "why6": [(0.4, "First, how a screwdriver loses its grip. Twist the bit, and it presses on the wall of the recess."),
             (7.8, "If that wall leans, it pushes back at an angle, and part of that push lifts the bit."),
             (12.8, "Friction holds it down, up to a point. Whatever friction can't hold, your push has to."),
             (18.2, "Push too little, and the bit climbs out. That's cam-out.")],
    "cutwalls": [(0.5, "Here are the real walls, cut in half right where the bit pushes."),
                 (6.0, "Phillips's walls lean about four degrees: just enough for the bit to ride up."),
                 (13.0, "Torx's stand straight up. There's nothing to climb.")],
    "race6": [(0.5, "Now the race. Six screws, straight from the box, and a drill twisting harder and harder."),
              (14.0, "Pozidriv pops first. Then Phillips. Hex strips. Robertson goes, then slotted."),
              (24.0, "Torx is still holding, at more than twice what a strong hand can twist.")],
    "side5": [(0.5, "Push sideways along a slot, and nothing but friction holds the blade."),
              (10.5, "A three-and-a-half kilogram nudge slid the slotted screwdriver right out. "
                     "Every other drive has walls all the way round.")],
    "rank6": [(0.5, "So here's the ranking, and here's what people actually buy."),
              (3.6, "The winner, Torx, isn't either country's favourite. And America's favourite came fifth."),
              (10.6, "That's partly on purpose: the 1949 Phillips design kept a little throw-out, "
                     "so power drivers would kick out instead of overtightening.")],
    "ruled_perf": [(0.3, "The best performer isn't the best seller. Performance: ruled out.")],
    "ask_dur": [(0.3, "Suspect two: durability. Maybe one wears out slower.")],
    "durable6": [(0.5, "Screwdriver bits wear out. Every screw wears its bit down a little: a drywaller goes through "
                       "a Phillips bit every five to seven hundred screws."),
                 (10.4, "The tip wears down the most, so its sides end up more sloped. "
                        "And the more slope, the more easily the bit rides up and out."),
                 (19.9, "A new Phillips bit slipped at five; worn out, at under two and a half. Half the twist. "
                        "Torx never slipped, new or worn."),
                 (29.8, "Now twist until something breaks: the screw, or the bit? With Phillips, it's the screw: its head gets chewed up. "
                        "With Torx, it's the bit, after fifty-eight percent more twist. "
                        "A chewed-up screw is stuck in your project. A broken bit, you just replace.")],
    "ruled_dur": [(0.3, "Torx lasts longest. Phillips wears out first, and it's still America's favourite. Ruled out.")],
    "ask_cost": [(0.3, "Suspect three: cost. Maybe one is cheaper.")],
    "cost6": [(0.4, "Same seller, same screw, only the drive changed. The price moves five to thirty percent, "
                    "in no fixed direction."),
              (13.0, "And the matching bits? DeWalt charges exactly the same for Phillips, square or Torx, in both countries. "
                     "Cost can't explain it.")],
    "ruled_cost": [(0.3, "No drive is reliably cheaper. Cost: ruled out.")],
    "ask_make": [(0.3, "Suspect four: ease of making. Maybe one is easier to manufacture.")],
    "made6": [(0.4, "Screws start as steel wire. A machine called a header cuts off a short slug for each one."),
              (5.4, "One blow squeezes a rough head. Nothing is cut away: the steel flows like very stiff clay."),
              (10.4, "A second blow finishes the head and presses the recess in, with a punch shaped like the bit."),
              (21.0, "Same machine, same two blows, for all six."),
              (29.6, "The fussiest punch to keep alive? Phillips's. One can be worn out after ten to twenty thousand heads.")],
    "taper": [(0.3, "And why do so many recesses have sloping walls? Because the punch has to get back out."),
              (6.9, "With straight walls, the steel falls away from the punch, and the socket comes out the wrong size."),
              (15.3, "Squeezed steel springs back and grips, like a cork in a bottle."),
              (20.1, "Straight walls rub the whole way out. Tapered walls let go the moment the punch lifts."),
              (29.1, "So the taper is a trade: enough to make the socket, not so much that the bit climbs out."),
              (38.6, "Torx gets its straight walls with a trick: rounded lobes that steer the steel outward.")],
    "ruled_make": [(0.3, "All six are punched the same way, and Phillips's punch is the fussiest. Ruled out.")],
    "ask_hist": [(0.3, "So what was it? A man, a car company, and a patent.")],
    "canada6": [(2.0, "The answer isn't in the metal. It's in a business deal that never happened."),
                (12.0, "Peter Robertson cut his hand when a screwdriver slipped out of a slotted screw. "
                       "His answer: a square socket, punched into the head. Patented in 1909."),
                (24.0, "In 1908 he opened the world's first socket-screw factory, in Milton, Ontario. "
                       "The taper holds the screw on the bit, so you can drive it one-handed."),
                (36.0, "Carmakers loved it. Ford's Canadian plants were said to save two dollars and sixty cents a car."),
                (47.0, "But Ford wanted a big say in how and where the screws were made. Robertson refused. "
                       "So the square screw stayed Canadian."),
                (58.0, "Phillips did the opposite: it licensed everyone. GM put Phillips screws in the 1936 Cadillac, "
                       "and the US went Phillips."),
                (69.0, "Then the tools followed. Every toolbox, every bit set, every assembly line. "
                       "A century later, the border is still there in the hardware aisle.")],
    "solved": [(0.3, "Not performance, durability, cost or manufacturing. A patent, a deal that never happened, and habit. "
                     "Case closed.")],
    "ask_torx": [(0.3, "But if Torx is the best, why isn't it number one?")],
    "torx6": [(0.5, "It showed up late. Torx arrived sixty years after Robertson, and stayed under patent until 1988. "
                    "By then, every toolbox already had a Phillips screwdriver."),
              (12.8, "It wants the exact bit for each size. And big buyers stick with what they know: "
                     "tradition tends to be the deciding factor."),
              (23.4, "But it's winning, one job at a time. US car makers switched from the late eighties. "
                     "And on deck screws, star drive is already number one, on both sides of the border.")],
    "verdict4": [(0.5, "So which screw head is best? Torx, overall. Robertson when you drive straight, and it's Canada's pick."),
                 (14.0, "Pozidriv, if you keep it straight. Hex is strong, but pushes out. Slotted slips sideways. "
                        "And Phillips is the easiest to pop out."),
                 (24.0, "Whatever the head: the right size bit, a firm straight push, and a fresh bit.")],
}


def build():
    import assemble6  # noqa: F401  (sets the running order)
    import assemble4 as A4
    O, total = A4.timeline()
    rows = []
    for s in A4.SECS:
        for dt, line in LINES.get(s, []):
            rows.append((O[s] + dt, s, line))
    rows.sort()
    md = ["# Cam-out, sixth cut: narration script", "",
          f"For a voice to be added later. The film is {int(total // 60)}:{total % 60:04.1f} long. Each line starts at the "
          "time shown and should finish before the next; the lines follow the on-screen captions, so the film still "
          "works with the sound off. About 2.5 words a second.", "",
          "| Start | Section | Line |", "|---|---|---|"]
    for t, s, line in rows:
        md.append(f"| {int(t // 60)}:{t % 60:04.1f} | {s} | {line} |")
    out = os.path.join(HERE, "..", "..", "videos", "copy", "camout6_NARRATION.md")
    open(out, "w").write("\n".join(md) + "\n")
    json.dump([dict(t=round(t, 2), section=s, text=line) for t, s, line in rows],
              open(os.path.join(HERE, "out", "narration6.json"), "w"), indent=1)
    # check each line fits before the next
    for (t0, s0, l0), (t1, s1, l1) in zip(rows, rows[1:]):
        need = len(l0.split()) / 2.6
        if t0 + need > t1 + 0.3:
            print(f"  tight: {s0} at {t0:.1f}: {len(l0.split())} words in {t1 - t0:.1f} s")
    print("wrote", out, len(rows), "lines")


if __name__ == "__main__":
    build()
