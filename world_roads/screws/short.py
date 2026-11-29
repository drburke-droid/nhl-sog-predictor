"""The vertical Short (1080x1920): Phillips vs Torx, from the same runs as the film.

    python short.py [still times...]      # out/camout_SHORT.mp4
"""
import os, sys, math, json, subprocess, time
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import look as L
from look import smooth, fade
import views as V
import film as F

SW, SH = 1080, 1920
DUR = 52.0


class VCanvas(L.Canvas):
    def __init__(self):
        base = np.zeros((SH, SW, 3), np.uint8)
        base[:] = L.BG
        self.base = Image.fromarray(base).convert("RGBA")
        self.layer = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        from PIL import ImageDraw
        self.d = ImageDraw.Draw(self.layer)

    def flush(self):
        self.base = Image.alpha_composite(self.base, self.layer)
        self.layer = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        from PIL import ImageDraw
        self.d = ImageDraw.Draw(self.layer)

    def paste(self, img, x, y, a=1.0):
        self.flush()
        arr = np.asarray(self.base).copy()
        h, w = img.shape[:2]
        reg = arr[y:y + h, x:x + w, :3].astype(np.float32)
        arr[y:y + h, x:x + w, :3] = (reg * (1 - a) + img[:, :, :3].astype(np.float32) * a).astype(np.uint8)
        self.base = Image.fromarray(arr, "RGBA")

    def say(self, lines, a, y=1640, size=56, col=L.INK):
        if a <= 0:
            return
        if isinstance(lines, str):
            lines = [lines]
        for k, s in enumerate(lines):
            self.text((SW / 2, y + k * size * 1.25), s, size, col, a, "SemiBold", anchor="mm")


def vtile(c, key, t_sim, x, y, w, h, label, a=1.0, replay=None, Tfull=10.0, show_T=True):
    js, r = V.run(key)
    te = min(t_sim, r["t"][-1])
    img = V.cutaway(key, te, w, h, span=1.5, replay=replay)
    c.paste(img, x, y, a)
    c.rect((x, y, x + w, y + h), None, a, outline=(60, 62, 66), width=2)
    rd = V.readings(key, t_sim)
    c.text((x + 6, y - 64), label, 44, L.DRIVE_COL[js["drive"]], a, "SemiBold")
    if show_T:
        c.text((x + w - 6, y - 60), f"{rd['T']:.1f} N·m", 42, L.TWIST, a, "SemiBold", anchor="ra")
    if rd["failed"]:
        c.label((x + w / 2, y + h / 2), {"cam-out": "CAM-OUT", "stripped": "STRIPPED"}.get(rd["outcome"], "GAVE WAY"), a, 64, L.FAIL,
                anchor="mm", weight="Bold", box=True)
    elif t_sim >= r["t"][-1] - 1e-4:
        c.label((x + w / 2, y + h / 2), "HOLDS", a, 64, L.HOLD, anchor="mm", weight="Bold", box=True)
    return rd


def frame(t):
    c = VCanvas()
    # 1. the cold open, letterboxed, 0 .. 10 s
    if t < 10.4:
        i = min(int(t * 30), 299)
        p = F.plate_frame("open", i)
        p = np.asarray(Image.fromarray(p).resize((SW, SW * 9 // 16), Image.LANCZOS))
        a = fade(t, 0.0, 10.4, 0.3, 0.5)
        c.paste(p, 0, 620, a)
        c.text((SW / 2, 300), "Why do Phillips", 84, L.INK, a, "Display", anchor="mm")
        c.text((SW / 2, 400), "bits climb out?", 84, L.INK, a, "Display", anchor="mm")
        m = F.plate_meta("open").get(str(i), {})
        js = F.res("open_phillips")
        c.text((SW / 2, 1380), f"twist {max(m.get('T', 0), 0):.1f} N·m", 56, L.TWIST, a, "SemiBold", anchor="mm")
        if m.get("ts", 0) >= js["t_fail"]:
            c.label((SW / 2, 1500), "CAM-OUT", a, 72, L.FAIL, anchor="mm", weight="Bold", box=True)
        c.say("A simulation, not an animation", fade(t, 1.0, 10.0), y=1700, size=40, col=L.INK_SOFT)
        return c.frame()
    # 2. the walls, 10 .. 24 s
    if t < 24.4:
        a = fade(t, 10.4, 24.4, 0.5, 0.5)
        c.text((SW / 2, 170), "It's the walls", 84, L.INK, a, "Display", anchor="mm")
        for k, (key, lab, lean) in enumerate((("mu10_phillips", "Phillips", "walls lean 4.1°"),
                                               (F.any_run("torx"), "Torx", "walls upright, 0°"))):
            y = 420 + k * 620
            vtile(c, key, V.T0, 60, y, 960, 440, lab, a, show_T=False)
            c.text((SW - 66, y - 60), lean, 40, L.INK, a, "Medium", anchor="ra")
        c.say(["A leaning wall pushes the bit up.", "Only friction holds it in."], fade(t, 12.0, 24.0), y=1640, size=48)
        return c.frame()
    # 3. make it slippery, 24 .. 40 s
    if t < 40.4:
        a = fade(t, 24.4, 40.4, 0.5, 0.5)
        c.text((SW / 2, 150), "Make it slippery", 84, L.INK, a, "Display", anchor="mm")
        ts = F.ramp_time(t, 25.5, 11.0)
        vtile(c, "mu06_phillips", ts, 60, 420, 960, 440, "Phillips, oiled", a)
        vtile(c, "x_nopush_oil", ts, 60, 1040, 960, 440, "Torx, greased, no push", a)
        c.say(["Phillips: oiled (μ 0.06), pushed with 100 N", "Torx: greased (μ 0.03), not pushed at all"],
              fade(t, 25.0, 40.0), y=1610, size=40, col=L.INK_SOFT)
        return c.frame()
    # 4. the end card
    a = fade(t, 40.4, DUR, 0.5, 0.8)
    c.text((SW / 2, 640), "Torx walls don't lean.", 70, L.INK, a, "Display", anchor="mm")
    c.text((SW / 2, 740), "There's nothing to climb.", 70, L.INK, a, "Display", anchor="mm")
    c.text((SW / 2, 960), "Six screw heads, tested to failure:", 44, L.INK_SOFT, a, "Medium", anchor="mm")
    c.text((SW / 2, 1030), "full video on the channel", 44, L.INK_SOFT, a, "Medium", anchor="mm")
    return c.frame()


def render():
    out = os.path.join(HERE, "out", "camout_SHORT_noaudio.mp4")
    n = int(DUR * 30)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SW}x{SH}",
                          "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                          out], stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(n):
        p.stdin.write(np.ascontiguousarray(frame(i / 30)).tobytes())
        if i % 150 == 0:
            print(f"short {i}/{n} {time.time() - t0:.0f}s", flush=True)
    p.stdin.close()
    p.wait()
    return out


def cues():
    out = []
    # the cold open: the same cues as the film's opening
    oc = F.SECTIONS["open"]().cues()
    out += [c for c in oc if c[0] < 10.4]
    # the slippery test: Phillips climbs out
    tf = F.fail_time("mu06_phillips", 25.5, 11.0)
    if tf:
        out.append((tf, "clack", {"vel": 1.0}))
    out.append((25.5, "whir", {"ct": [0, 11.0], "cT": [0, 10.0], "Tfull": 10.0, "vel": 0.5}))
    return out


def finish(video):
    import music, assemble
    mix = music.mixdown(DUR, lambda t: 1 if t < 10 else (2 if t < 40 else 1.5), cues())
    raw = os.path.join(HERE, "out", "short_score_raw.wav")
    wav = os.path.join(HERE, "out", "short_score.wav")
    music.write(mix, raw)
    assemble.loudnorm(raw, wav, I=-14.0)
    final = os.path.join(HERE, "out", "camout_SHORT.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", final], check=True)
    print("wrote", final)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for x in sys.argv[1:]:
            Image.fromarray(frame(float(x))).save(os.path.join(HERE, "out", f"short_{float(x):.1f}.png"))
    else:
        finish(render())
