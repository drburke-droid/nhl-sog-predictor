# =====================================================================
#  THE SHOTS (camera states), defined at build time so set pieces can be aimed at
# =====================================================================
PALATINE = (41.8892, 12.4875)
def shots():
    CAM_STATES.clear()
    C0 = ('xy', 0.0, 0.0)
    # --- the opening: across the rotunda at standing height, then a glide in over the rail to the valley
    cam(0.0, C0, 0.0, 6.2, -48, 8.5, 24, 6.3)
    cam(3.0, C0, 0.0, 3.6, -36, 12, 26, 6.0)
    cam(5.6, ('xy', 0.05, -0.55), 0.0, 1.25, -18, 17, 30, 5.0)
    cam(8.5, LL(*PALATINE), 0.0, 0.62, -10, 26, 32, 4.5)
    cam(11.0, LL(41.8930, 12.4850), 0.0, 0.95, 5, 42, 30, 6.0)
    cam(14.5, LL(*PALATINE), 0.0, 0.30, 15, 28, 35, 4.0)
    cam(24.5, LL(*PALATINE), 0.0, 0.16, 40, 22, 40, 3.2)
