"""The six drives, as solids: a countersunk #10 / M5 screw head with each recess, and the bit that fits it.

Coordinates in mm. The screw axis is z, the head's top face is z = 0 and the head's metal is below it.
Each drive gives, at height z, the 2D signed distance of the recess cross-section (negative inside the
hole) and the floor of the hole; and the same for its bit (negative inside the bit's steel). The bit is
written in the head's frame, seated.

    D = DRIVES["torx"]          # slotted, phillips, pozidriv, square, hex, torx
    head = D.head_grid(h)       # signed distance grid of the head's metal (see grid.py)
    bit  = D.bit_grid(h)

Dimensions and their sources are in ACCURACY.md.
"""
import math
import numpy as np
import sdf2

R_HEAD = 4.6                 # head radius (dk 9.2 mm, an ISO 7046 / #10 flat head)


def _rect(X, Y, hx, hy):
    """signed distance to the box |x| < hx, |y| < hy"""
    qx, qy = np.abs(X) - hx, np.abs(Y) - hy
    out = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    return out + np.minimum(np.maximum(qx, qy), 0)


def round_and(a, b, r):
    """intersection of two shapes (signed distances a, b) with the convex edge between them rounded by r"""
    if r <= 0:
        return np.maximum(a, b)
    u = np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0))
    return np.minimum(-r, np.maximum(a, b)) + u


def wedge(X, Y, ax, ay, ang, half):
    """signed distance to the infinite 2D wedge with apex (ax, ay), opening toward angle ang, half-angle half"""
    ux, uy = math.cos(ang), math.sin(ang)
    px, py = X - ax, Y - ay
    s = px * ux + py * uy
    w = np.abs(-px * uy + py * ux)
    sh, ch = math.sin(half), math.cos(half)
    on_edge = s * ch + w * sh >= 0
    return np.where(on_edge, -s * sh + w * ch, np.hypot(s, w))


class Drive:
    key = name = ""
    year = ""
    L = 4.8                  # half-width of the head's grid (covers the whole head)
    zmin = -3.4              # bottom of the grid
    bit_L = 3.6
    bit_top = 2.0            # the bit is modelled up to here (mm above the head's face)
    clear = 0.025            # bit-to-recess clearance per side (mm), where the bit is the recess shrunk
    r_edge = 0.05            # the recess's top edge is broken (rounded) by this much
    wall = 0.0               # tilt of the driving walls from the axis (degrees)
    fa_depth = 0.4           # fall-away at the mouth: over the top fa_depth mm the walls lean out to
    fa_chord = 12.5          # fa_chord degrees from the axis (cold-heading leaves this; ISO 10664, US 3,237,506)
    tip_z = -1.5
    start_lift = 0.05        # the bit starts this far above its nominal seat and is pushed home

    # --- the recess's cross-section at height z (negative inside the hole), before fall-away
    def hole2(self, X, Y, z):
        raise NotImplementedError

    def floor(self, X, Y):
        raise NotImplementedError

    def fallaway(self, z):
        k = math.tan(math.radians(self.fa_chord)) - math.tan(math.radians(self.wall))
        return max(0.0, z + self.fa_depth) * max(k, 0.0)

    # --- the bit (default: the recess shrunk by the clearance, cut flat at tip_z)
    def bit2(self, X, Y, z):
        return self.hole2(X, Y, z) + self.clear

    def bit_tip(self, X, Y):
        return np.full_like(X, self.tip_z)

    # --- 3D
    def head_phi(self, X, Y, z):
        """signed distance (approx.) to the head's metal at height z (2D arrays X, Y)"""
        r = np.hypot(X, Y)
        hole = np.maximum(self.hole2(X, Y, min(z, 0.0)) - self.fallaway(min(z, 0.0)), self.floor(X, Y) - z)
        metal = round_and(np.full_like(X, z), -hole, self.r_edge)     # below the face, outside the hole
        return np.maximum(metal, r - R_HEAD).astype(np.float32)

    def bit_phi(self, X, Y, z):
        return np.maximum(np.maximum(self.bit2(X, Y, z), self.bit_tip(X, Y) - z), z - self.bit_top).astype(np.float32)


# ======================================================================== slotted
class Slotted(Drive):
    key, name, year = "slotted", "Slotted", "1400s"
    n = 1.30                 # slot width (ISO 1580 M5-class slot, 1.26 .. 1.51)
    t = 1.4                  # slot depth
    blade_w = 6.5            # blade 1.2 x 6.5 (ISO 2380-1)
    blade_t = 1.2
    wedge_deg = 5.0          # Form A tip: 10 +- 3 degrees included, so 5 per face (ISO 2380-1)
    tip_z = -0.90

    def hole2(self, X, Y, z):
        return np.abs(Y) - self.n / 2 + 0 * X

    def floor(self, X, Y):
        return np.full_like(X, -self.t)

    def bit2(self, X, Y, z):
        half = self.blade_t / 2 + (z - self.tip_z) * math.tan(math.radians(self.wedge_deg))
        return _rect(X, Y, self.blade_w / 2, half)


# ======================================================================== Phillips PH2
class Phillips(Drive):
    key, name, year = "phillips", "Phillips", "1936"
    wall = 4.13              # flank tilt: asin(sin 5deg45' x sin 46deg), root angle and 92-degree flutes (ISO 4757)
    e0 = 2.45                # wing ends at the face: m = 4.9 mm (ISO 7046 M5)
    wing_ang = 26.5          # wing ends on a cone at 26 deg 30' to the axis (ISO 4757, ISO 8764-1)
    flute = 92.0             # wing-to-wing flute angle (ISO 4757)
    f_ref, z_ref = 0.70, -2.0    # wing width f (ISO 4757: 0.66 .. 0.74) at 2 mm deep
    r_corner = 0.30          # wing-end corners, rounder than the bit's (modelling choice, see ACCURACY.md)
    depth = 3.0
    # the PH2 bit (ISO 8764-1)
    bit_f = 0.615            # f 0.59 .. 0.64
    bit_wall = 3.95          # from its root angle 5deg30'
    bit_r = 0.10
    bit_end_clear = 0.02
    tip_z = -2.55
    start_lift = 0.30
    nose = 19.0              # nose cone, 19 degrees from flat

    def section(self, X, Y, z, f_ref, wall, e_off, rc, runout=None):
        zz = z if runout is None else min(z, runout)
        e = self.e0 + zz * math.tan(math.radians(self.wing_ang)) - e_off
        w = f_ref + (z - self.z_ref) * 2 * math.tan(math.radians(wall))
        dr = w / math.sqrt(2)
        if runout is not None and z > runout:
            dr += (z - runout) * 0.55                    # the flutes run out into the shank
        fl = None
        for k in range(4):
            a = math.pi / 4 + k * math.pi / 2
            wk = wedge(X, Y, dr * math.cos(a), dr * math.sin(a), a, math.radians(self.flute / 2))
            fl = wk if fl is None else np.minimum(fl, wk)
        return round_and(np.hypot(X, Y) - e, -fl, rc)

    def hole2(self, X, Y, z):
        return self.section(X, Y, z, self.f_ref, self.wall, 0.0, self.r_corner)

    def floor(self, X, Y):
        return -self.depth + np.hypot(X, Y) * math.tan(math.radians(self.nose))

    def bit2(self, X, Y, z):
        wear = self.clear - type(self).clear
        return self.section(X, Y, min(z, 1.2), self.bit_f, self.bit_wall, self.bit_end_clear, self.bit_r) + wear

    def section_bit(self, X, Y, z):
        return self.section(X, Y, z, self.bit_f, self.bit_wall, self.bit_end_clear, self.bit_r, runout=1.3)

    def bit_tip(self, X, Y):
        return self.tip_z + np.hypot(X, Y) * math.tan(math.radians(self.nose))


# ======================================================================== Pozidriv PZ2
class Pozidriv(Phillips):
    key, name, year = "pozidriv", "Pozidriv", "1962"
    wall = 0.0               # parallel driving flanks (ISO 8764-1 fig. 2; US 3,237,506)
    f = 1.03                 # wing width (ISO 4757: 1.03)
    bit_f = 1.00             # ISO 8764-1: 0.95 .. 1.00
    r_corner = 0.30          # r1 <= 0.38
    bit_r = 0.20             # 0.15 .. 0.30
    cone0 = 1.35             # the centre cone at the face, 26 degrees half-angle
    rib_w, bit_rib_w = 0.42, 0.36
    rib0 = 1.95              # secondary grooves at 45 degrees reach this radius at the face

    def section(self, X, Y, z, f, e_off, rc, rib_w, runout=None):
        tw = math.tan(math.radians(self.wing_ang))
        if runout is not None and z > runout:
            f = f + (z - runout) * 1.1
            rib_w = rib_w + (z - runout) * 1.1
            z = runout
        e = self.e0 + z * tw - e_off
        cross = np.minimum(np.abs(Y) - f / 2, np.abs(X) - f / 2)
        main = round_and(np.hypot(X, Y) - e, cross, rc)
        c = max(self.cone0 + z * math.tan(math.radians(26.0)) - e_off, 1e-3)
        cone = np.hypot(X, Y) - c
        cs = math.cos(math.pi / 4)
        U, V = (X + Y) * cs, (Y - X) * cs
        s = self.rib0 + z * tw - e_off
        ribs = round_and(np.hypot(X, Y) - s, np.minimum(np.abs(V) - rib_w / 2, np.abs(U) - rib_w / 2), rc * 0.5)
        return np.minimum(np.minimum(main, cone), ribs)

    def hole2(self, X, Y, z):
        return self.section(X, Y, z, self.f, 0.0, self.r_corner, self.rib_w)

    def bit2(self, X, Y, z):
        wear = self.clear - type(self).clear
        return self.section(X, Y, min(z, 1.2), self.bit_f, self.bit_end_clear, self.bit_r, self.bit_rib_w) + wear

    def section_bit(self, X, Y, z):
        return self.section(X, Y, z, self.bit_f, self.bit_end_clear, self.bit_r, self.bit_rib_w, runout=1.3)


# ======================================================================== Robertson (square) #2
class Square(Drive):
    key, name, year = "square", "Robertson", "1908"
    a0 = 3.10                # side at the face (Wera: recess 3.1 at the top; tool 2.85)
    wall = 3.0               # "inclined at an angle of substantially 3 degrees" (US 2,936,010)
    r = 0.20
    bit_r = 0.30
    t = 2.6
    tip_z = -2.3

    def side(self, z):
        return self.a0 + 2 * z * math.tan(math.radians(self.wall))

    def hole2(self, X, Y, z, r=None):
        r = self.r if r is None else r
        a = self.side(z) / 2 - r
        return _rect(X, Y, a, a) - r

    def floor(self, X, Y):
        return -self.t - (self.a0 / 2 - np.maximum(np.abs(X), np.abs(Y))) * 0.5   # shallow conical bottom

    def bit2(self, X, Y, z):
        return self.hole2(X, Y, min(z, 1.2), self.bit_r) + self.clear


# ======================================================================== hex socket 4 mm
class Hex(Drive):
    key, name, year = "hex", "Hex", "1910s"
    s = 4.05                 # socket across flats (ISO 4762 M5: 4.020 .. 4.095)
    key_s = 3.98             # key (ISO 2936: 3.95 .. 4.00)
    r = 0.25                 # socket corners: e >= 4.583 (ISO 4762)
    key_r = 0.37             # key corners: e = 4.43 .. 4.53 (ISO 2936)
    t = 2.5                  # socket depth (ISO 4762 M5: t >= 2.5)
    tip_z = -2.3

    def hole2(self, X, Y, z, s=None, r=None):
        s = self.s if s is None else s
        r = self.r if r is None else r
        P = sdf2.regular(6, s / 2 - r)
        return sdf2.poly(X[0], Y[:, 0], P) - r

    def floor(self, X, Y):                                              # 118-degree drill point below the walls
        return -self.t - (self.s / math.sqrt(3) - np.hypot(X, Y)) / math.tan(math.radians(59))

    def bit2(self, X, Y, z):
        return self.hole2(X, Y, z, self.key_s, self.key_r) + (self.clear - type(self).clear)


# ======================================================================== Torx T25
class Torx(Drive):
    key, name, year = "torx", "Torx", "1967"
    A, B, re = 4.48, 3.21, 0.375         # T25 recess (ISO 10664: A 4.45 .. 4.5, B 3.17 .. 3.25, re ~ 0.37)
    bA, bB, bre = 4.40, 3.15, 0.37       # T25 bit (Wera A 4.40)
    t = 1.9                  # wall depth (ISO 14583 M5 penetration 1.52 .. 1.91)
    tip_z = -1.75
    _cache = {}

    def _prof(self, X, Y, A, B, re):
        k = (X.shape, float(X[0, 0]), float(X[0, -1]), A, B, re)
        if k not in self._cache:
            P, _ = sdf2.hexalobular(A, B, re)
            self._cache[k] = sdf2.poly(X[0], Y[:, 0], P)
        return self._cache[k]

    def hole2(self, X, Y, z):
        return self._prof(X, Y, self.A, self.B, self.re)

    def floor(self, X, Y):
        return -self.t - (self.A / 2 - np.hypot(X, Y)) / math.tan(math.radians(60))

    def bit2(self, X, Y, z):
        return self._prof(X, Y, self.bA, self.bB, self.bre) + (self.clear - type(self).clear)


DRIVES = {D.key: D() for D in (Slotted, Phillips, Pozidriv, Square, Hex, Torx)}


# ======================================================================== render-only bit body
def _hex2(X, Y, s, r=0.25):
    q = np.abs(np.stack([X, Y]))
    # hexagon with flats facing +-y, apothem s/2, corners rounded by r
    a = s / 2 - r
    k = np.array([-0.8660254, 0.5])
    x, y = np.abs(X), np.abs(Y)
    d = np.minimum(k[0] * x + k[1] * y, 0.0)
    x2, y2 = x - 2 * d * k[0], y - 2 * d * k[1]
    x3 = x2 - np.clip(x2, -a / math.sqrt(3), a / math.sqrt(3))
    y3 = y2 - a
    return np.hypot(x3, y3) * np.sign(y3) - r


def bit_body_phi(D, X, Y, z, shank=6.35):
    """the whole bit for rendering: the working tip, a turned neck flaring to the 1/4-inch hex shank, the
    shank above. Cross bits (Phillips, Pozidriv) keep their wings growing up the 26.5-degree cone until they
    meet the shank, as real ones do. Signed distance (approx.)"""
    cross = D.key in ("phillips", "pozidriv", "slotted")
    z1, z2 = (4.2, 6.5) if cross else (3.2, 6.5)
    sec = getattr(D, "section_bit", D.bit2)
    prof = sec(X, Y, z)
    tip = np.maximum(prof, D.bit_tip(X, Y) - z)
    if z <= z1:
        return tip.astype(np.float32)
    p1 = sec(X, Y, z1)
    px = X[0, 1] - X[0, 0]
    if cross:
        r0 = float(np.hypot(X, Y)[p1 < 0].max()) * 0.97                # as wide as the wings
    else:
        r0 = float(np.sqrt((p1 < 0).sum() * px * px / math.pi)) * 0.9  # equal-area radius of the tip
    u = min(1.0, (z - z1) / (z2 - z1))
    u = u * u * (3 - 2 * u)
    r = np.hypot(X, Y)
    neck = r - (r0 + (shank / 2 * 1.04 - r0) * u)
    body = np.maximum(neck, _hex2(X, Y, shank))
    cap = np.maximum(tip, z - (z1 + 0.6))
    return np.minimum(body, cap).astype(np.float32)
