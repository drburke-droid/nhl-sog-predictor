"""The explainer diagram: a bit's flank against a recess wall that leans, and the forces on the bit.

Drawn in 2D with PIL, in screen pixels. The wall's lean, the arrows and the labels animate in.
"""
import math
import numpy as np
import look as L


def rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def hatch_poly(c, pts, col, hatch_col, a=1.0, step=16, ang=45):
    """a filled polygon with diagonal hatching (a drawing's section fill)"""
    c.poly(pts, col, a)
    if a <= 0:
        return
    from PIL import Image, ImageDraw
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1, y0, y1 = int(min(xs)), int(max(xs)) + 1, int(min(ys)), int(max(ys)) + 1
    w, h = x1 - x0, y1 - y0
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(p[0] - x0, p[1] - y0) for p in pts], fill=255)
    lines = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(lines)
    t = math.tan(math.radians(ang))
    for k in range(-h, w + h, step):
        d.line([(k, 0), (k + h / t, h)], fill=255, width=2)
    m = np.minimum(np.asarray(mask), np.asarray(lines)).astype(np.float32) / 255 * a * 0.55
    c.flush()
    arr = np.asarray(c.base).astype(np.float32)
    reg = arr[y0:y1, x0:x1, :3]
    arr[y0:y1, x0:x1, :3] = reg * (1 - m[..., None]) + np.array(hatch_col, np.float32) * m[..., None]
    from PIL import Image as I
    c.base = I.fromarray(arr.astype(np.uint8), "RGBA")


def wall_scene(c, lean_deg, t_arrows, a=1.0, cx=1000, cy=540, scale=1.0, mu=None, push=None, labels=True,
               friction=0.0):
    """the wall (right) leaning back by lean_deg, the bit's flank against it (left), and the forces.
    t_arrows: 0..1 how far the arrows have grown; friction: 0..1 to show friction's share.
    Returns the screen geometry used."""
    s = scale
    lean = math.radians(lean_deg)
    up = np.array([math.sin(lean), -math.cos(lean)])        # along the face, upward on screen
    nrm = np.array([-math.cos(lean), -math.sin(lean)])      # out of the wall, toward the bit
    P = np.array([cx, cy], float)
    top, bot = P + up * 330 * s, P - up * 300 * s
    wall = [tuple(top), (top[0] + 600 * s, top[1]), (bot[0] + 600 * s, bot[1]), tuple(bot)]
    hatch_poly(c, wall, L.HEAD, (110, 114, 120), a, ang=45)
    btop, bbot = P + up * 250 * s, P - up * 210 * s
    lx = min(btop[0], bbot[0]) - 340 * s
    bit = [tuple(btop), (lx, btop[1]), (lx, bbot[1]), tuple(bbot)]
    hatch_poly(c, bit, (74, 98, 128), (52, 70, 94), a, ang=-45)
    c.line([tuple(top), tuple(bot)], L.INK, a, 4)
    if labels:
        c.text((top[0] + 300 * s, top[1] + 30 * s), "screw head", 30, (52, 54, 58), a, "SemiBold", anchor="ma")
        c.text(((lx + btop[0]) / 2, btop[1] + 24 * s), "bit", 30, (210, 222, 238), a, "SemiBold", anchor="ma")
    geo = dict(P=P, up=up, nrm=nrm, top=top, bot=bot)
    if t_arrows <= 0:
        return geo
    u = L.smooth(t_arrows / 0.35)
    F = 230 * s
    c.arrow(P + np.array([-F - 40 * s, 0]), P + np.array([-F - 40 * s + F * u, 0]) + np.array([-8, 0]), L.TWIST, a, 14, 36)
    if labels:
        c.text((P[0] - F - 40 * s, P[1] + 22 * s), "twist", 32, L.TWIST, a * u, "SemiBold")
    if t_arrows > 0.35:
        v = L.smooth((t_arrows - 0.35) / 0.3)
        N = F / max(math.cos(lean), 0.3)
        tip = P + nrm * N * v
        c.arrow(P, tip, L.INK, a, 10, 30)
        if labels:
            c.text((tip[0] - 16, tip[1] - 46 * s), "the wall pushes back", 28, L.INK, a * v, "Medium", anchor="ra")
        if lean_deg > 0.5 and t_arrows > 0.65:
            w_ = L.smooth((t_arrows - 0.65) / 0.35)
            lift = N * math.sin(lean)
            q = P + np.array([22 * s, -6])
            c.arrow(q, q + np.array([0, -lift * w_]), L.FAIL, a, 12, 30)
            if labels:
                c.text((q[0] + 22, q[1] - lift * w_ * 0.5), "lift", 32, L.FAIL, a * w_, "SemiBold", anchor="lm")
            # dotted projection from the reaction's tip
            if w_ > 0.5:
                pr = P + nrm * N
                for k in range(0, int(abs(pr[0] - q[0]) / 14)):
                    x = pr[0] + k * 14
                    c.line([(x, pr[1]), (x + 6, pr[1])], L.INK_DIM, a, 2)
    if friction > 0:
        fl = 150 * s * friction
        q = P - up * 30 * s + np.array([-14, 0])
        c.arrow(q, q - up * fl, L.HOLD, a, 10, 26)
        if labels:
            c.text((q[0] - up[0] * fl - 20, q[1] - up[1] * fl), "friction holds", 28, L.HOLD, a * min(1, friction * 2),
                   "SemiBold", anchor="rm")
    if push is not None and push > 0:
        q = np.array([(lx + btop[0]) / 2, btop[1] - 190 * s])
        c.arrow(q, q + np.array([0, 130 * s * push]), L.PUSH, a, 14, 32)
        if labels:
            c.text((q[0] + 26, q[1] + 10), "your push", 30, L.PUSH, a * push, "SemiBold")
    return geo


def lean_marker(c, geo, lean_deg, a=1.0, r=200):
    """the lean drawn between the vertical and the face, at the foot of the wall"""
    if a <= 0 or lean_deg < 0.2:
        return
    base = geo["bot"]
    vtop = base + np.array([0, -r * 1.35])
    for k in range(0, int(r * 1.35 / 16)):
        y = base[1] - k * 16
        c.line([(base[0], y), (base[0], y - 8)], L.INK_SOFT, a, 2)
    a0, a1 = -90.0, -90.0 + lean_deg
    th = np.radians(np.linspace(a0, a1, 24))
    pts = [tuple(base + r * np.array([math.cos(t), math.sin(t)])) for t in th]
    c.line(pts, L.INK, a, 3)
    m = base + (r + 30) * np.array([math.cos(math.radians(a1)), math.sin(math.radians(a1))])
    c.text(tuple(m + np.array([14, 0])), f"lean {lean_deg:.1f}°" if lean_deg < 10 else f"lean {lean_deg:.0f}°", 32, L.INK, a,
           "SemiBold", anchor="lm")
