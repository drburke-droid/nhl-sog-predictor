# =====================================================================
#  THE SHOTS (camera states), defined at build time so set pieces can be aimed at
# =====================================================================
# One continuous flight. The big changes of place use the opening titles' move: zoom in, tilt to top-down, pull
# out and spin to the next place (rise_turn); the rest are slow push-ins, cranes and orbits round each beat.
V_PALATINE = (41.8892, 12.4875)
V_COL = LL(41.89027, 12.49235)               # the Colosseum
V_FORUM = LL(41.8920, 12.4860)
V_CURIA = LL(41.8927, 12.4852)
V_JUPITER = LL(41.8924, 12.4817)
V_POMPEY = LL(41.8953, 12.4750)
V_CAESARF = LL(41.89372, 12.48525)
V_PANTH = LL(41.8987, 12.4768)
V_MAUSO = LL(41.90602, 12.47643)
V_STADIUM = LL(41.8989, 12.4731)
V_CENTRE = LL(41.8955, 12.4830)

def shots():
    CAM_STATES.clear(); CAM_CLEAR.clear()
    C0 = ('xy', 0.0, 0.0)
    # --- 0:00 the opening: across the rotunda at standing height, then a glide in over the rail to the valley
    cam(0.0, C0, 0.0, 6.2, -48, 8.5, 24, 6.3)
    cam(3.0, C0, 0.0, 3.6, -36, 12, 26, 6.0)
    cam(5.6, ('xy', 0.05, -0.55), 0.0, 1.25, -18, 17, 30, 5.0)
    cam(8.5, LL(*V_PALATINE), 0.0, 0.62, -10, 26, 32, 4.5)
    cam(11.0, LL(41.8930, 12.4850), 0.0, 0.95, 5, 42, 30, 6.0)
    cam(14.5, LL(41.8890, 12.4860), 0.0, 0.28, 5, 30, 35, 4.0)      # the huts on the Palatine's south-west corner
    cam(24.0, LL(41.8889, 12.4852), 0.0, 0.17, 25, 24, 40, 3.2)
    # --- c. 600 B.C. the marsh drains into the Forum
    cam(28.0, LL(41.8915, 12.4842), 0.0, 0.24, 30, 32, 35, 4.0)
    cam(31.8, LL(41.8919, 12.4855), 0.0, 0.18, 45, 28, 38, 3.5)
    # --- 509 B.C. the Temple of Jupiter: a low crane up its front
    cam(35.0, V_JUPITER, 0.004, 0.13, 62, 14, 35, 3.2)
    cam(40.5, V_JUPITER, 0.004, 0.19, 85, 30, 35, 3.6)
    # --- S.P.Q.R. the Curia and the Comitium, a slow orbit
    cam(44.0, V_CURIA, 0.002, 0.11, 70, 24, 38, 3.2)
    cam(49.5, V_CURIA, 0.002, 0.12, 110, 28, 38, 3.2)
    # --- c. 390 B.C. pull out into the haze; the wall rings the hills
    cam(52.8, LL(41.8935, 12.4890), 0.0, 0.70, 125, 55, 32, 7.0)
    cam(58.0, LL(41.8915, 12.4905), 0.0, 0.58, 150, 50, 32, 6.0)
    # --- 312 B.C. along the Appian Way
    cam(61.8, LL(41.8818, 12.4928), 0.0, 0.20, 195, 32, 35, 4.0)      # gravel, then the basalt
    cam(64.8, LL(41.8812, 12.4934), 0.0, 0.10, 212, 24, 35, 3.2)      # down among the carts
    cam(67.2, LL(41.8796, 12.4951), 0.0, 0.14, 222, 28, 35, 3.6)
    # --- 264-146 B.C. the brass map on the rail: the territory spreads round the Mediterranean
    cam(70.9, PN('map_plate'), 0.0, 0.150, -6, 55, 40, 5.0)
    cam(73.9, PN('map_plate'), 0.0, 0.135, 8, 60, 40, 5.0)
    # GoT move: rise off the map, tilt to top-down, spin and come down on the Campus Martius
    rise_turn(74.2, 80.6, PN('map_plate'), V_POMPEY, 8, 70, height=1.25, lens=30)
    # --- 55 B.C. Pompey's theatre
    cam(81.6, V_POMPEY, 0.004, 0.18, 70, 30, 35, 3.6)
    cam(85.4, V_POMPEY, 0.004, 0.15, 95, 25, 35, 3.4)
    # --- 46-44 B.C. Caesar's forum, then the grey day of the Ides by Pompey's curia
    cam(88.2, V_CAESARF, 0.003, 0.14, 115, 26, 35, 3.4)
    cam(91.2, V_CAESARF, 0.003, 0.16, 140, 30, 35, 3.6)
    cam(94.8, LL(41.8952, 12.4768), 0.003, 0.22, 120, 38, 35, 4.0)
    # --- 27 B.C. Augustus: the wave of marble sweeps the Forum from the Capitoline end
    cam(98.4, V_FORUM, 0.0, 0.27, 20, 40, 32, 5.0)
    cam(104.2, V_FORUM, 0.0, 0.22, 48, 36, 35, 4.5)
    # --- Augustan Rome on the Campus Martius: the Pantheon, the Altar of Peace, the mausoleum
    cam(108.6, LL(41.9015, 12.4765), 0.0, 0.42, 10, 42, 32, 6.0)
    cam(112.8, V_MAUSO, 0.003, 0.21, 22, 30, 35, 4.0)
    # GoT move across the whole city to the aqueduct arches in the east
    rise_turn(113.1, 118.0, V_MAUSO, ('xy', 1.024, -0.083), 22, -50, height=1.2, lens=30)
    # --- A.D. 52 the Aqua Claudia strides in on arches: side on as they march to Porta Maggiore, then down behind
    #     them for a drone's flight along the top at an even pace, level with the water as it runs in to the gate
    cam(118.8, ('xy', 1.066, -0.126), 0.006, 0.20, -50, 26, 32, 5.0)
    for k, (x, y) in enumerate(((1.0363, -0.0974), (1.0009, -0.0612), (0.9654, -0.0252), (0.9295, 0.0105),
                                (0.8927, 0.0454))):      # (close in over the water, at a drone's even pace)
        cam(121.2 + 0.95 * k, ('xy', x, y), 0.0105 - 0.00013 * k, 0.050, 18 + 4 * k, 33, 28, 7.0)
    # --- July 64 the fire, by night, from the east: up off the gate and on over the burning valley
    cam(127.0, ('xy', 0.64, 0.08), 0.004, 0.30, 55, 38, 30, 6.0)
    cam(129.6, LL(41.8895, 12.4885), 0.0, 0.56, 80, 42, 30, 7.0)
    cam(132.4, LL(41.8905, 12.4905), 0.0, 0.44, 120, 42, 32, 6.0)
    cam(135.4, LL(41.8918, 12.4950), 0.002, 0.26, 190, 32, 35, 4.5)       # dawn; the Golden House
    # --- A.D. 70-80 the Colosseum showpiece: a slow half orbit as it rises
    cam(138.6, V_COL, 0.006, 0.24, 200, 30, 32, 4.5)
    cam(143.2, V_COL, 0.008, 0.18, 160, 26, 35, 4.0)
    cam(148.2, V_COL, 0.008, 0.155, 115, 23, 35, 4.0)
    cam(153.2, V_COL, 0.008, 0.17, 70, 30, 35, 4.0)
    # --- A.D. 80 the games: in over the rim as the stands fill, a dive through the awning's opening down to the
    #     sand beside the bout (spectators all round), a slow drift round the gladiators, then straight up out
    cam(156.6, V_COL, 0.006, 0.15, 40, 40, 35, 4.0)
    cam(159.4, LC('arena'), 0.0, 0.075, 5, 60, 35, 5.0)
    cam(161.4, LC('arena_bout'), 0.0, 0.032, -40, 50, 35, 8.0)
    cam(163.4, LC('arena_bout'), 0.0, 0.012, -70, 10, 32, 14.0)
    cam(165.6, LC('arena_bout'), 0.0, 0.011, -50, 11, 32, 14.0)
    cam(167.4, LC('arena_bout'), 0.0, 0.040, -40, 62, 32, 8.0)
    CAM_CLEAR.append((161.6, 166.4, 0.0045))
    # --- A.D. 86 straight down into the arena floor (the new tunnels), then spin away to Domitian's stadium
    cam(169.6, V_COL, 0.0, 0.20, -20, 82, 32, 5.0)
    rise_turn(170.2, 175.4, V_COL, V_STADIUM, -20, 100, height=0.95, lens=30)
    cam(176.2, V_STADIUM, 0.002, 0.20, 100, 36, 35, 4.0)
    # --- A.D. 112 Trajan's Column: a crane from its foot
    cam(180.4, LL(41.8952, 12.4855), 0.0, 0.22, 150, 34, 32, 4.5)
    cam(185.6, LC('trajan_column'), -0.005, 0.08, 206, 20, 32, 3.0)    # down the Column's court, between the libraries
    cam(189.4, LC('trajan_column'), 0.004, 0.09, 220, 27, 32, 3.0)
    # --- c. 125 the Pantheon showpiece: push in, tilt to look straight down the oculus, ease back
    cam(193.6, LC('pantheon'), 0.0, 0.11, 0, 30, 35, 3.4)
    cam(196.6, LC('pantheon'), 0.0, 0.10, 20, 55, 35, 3.6)
    cam(200.0, LC('pantheon'), 0.0, 0.12, 40, 84, 35, 4.5)
    cam(203.0, LC('pantheon'), 0.0, 0.17, 70, 62, 35, 4.5)
    # --- 139 Hadrian's tomb by the river
    cam(206.8, LC('hadrian'), 0.0, 0.15, 150, 28, 35, 3.6)
    cam(209.6, LC('hadrian'), 0.0, 0.17, 175, 32, 35, 3.6)
    # --- the chariot races (GoT move south across the city)
    rise_turn(210.0, 214.6, LC('hadrian'), LC('circus_race'), 175, 330, height=1.0, lens=30)
    cam(215.4, LC('circus_race'), 0.0, 0.22, 330, 30, 32, 4.5)
    cam(219.6, LC('circus_race'), 0.0, 0.18, 300, 26, 35, 4.0)
    # --- 216 the Baths of Caracalla
    cam(223.4, LC('caracalla'), 0.0, 0.22, 330, 34, 32, 4.5)
    cam(227.2, LC('caracalla'), 0.0, 0.19, 10, 38, 32, 4.5)
    # --- 271 Aurelian's Walls: the board from on high as the ring closes
    cam(231.6, LL(41.8947, 12.4904), 0.0, 1.30, 15, 68, 30, 12.0)
    cam(236.0, LL(41.8947, 12.4904), 0.0, 1.22, 40, 70, 30, 12.0)
    # --- 312 Constantine's arch, then his basilica of St Peter
    # (looking down past the houses on the slope in front, so the name reads whole as it rises)
    cam(240.2, LC('arch_constantine'), 0.0, 0.085, 303, 46, 35, 3.0)
    cam(242.6, LC('arch_constantine'), 0.0, 0.10, 315, 50, 35, 3.2)
    rise_turn(243.0, 248.2, LC('arch_constantine'), LC('stpeter_old'), 325, 90, height=1.1, lens=30)
    cam(249.0, LC('stpeter_old'), 0.0, 0.20, 90, 32, 35, 4.0)
    # --- 410 the haze of the sack
    cam(253.0, LL(41.8905, 12.4880), 0.0, 1.15, 25, 50, 30, 10.0)
    # --- 476 back to the brass map: the West falls away
    cam(257.8, PN('map_plate'), 0.0, 0.15, 0, 56, 40, 5.0)
    cam(261.6, PN('map_plate'), 0.0, 0.14, 12, 60, 40, 5.0)
    # --- 537 the aqueducts run dry; Romans move down to the river bend
    cam(266.4, LL(41.8880, 12.5150), 0.004, 0.32, -40, 30, 32, 5.0)
    cam(270.8, LL(41.8990, 12.4740), 0.0, 0.55, 120, 48, 30, 7.0)
    # --- 609 the Pantheon becomes a church
    cam(273.8, LC('pantheon'), 0.0, 0.075, 330, 22, 35, 3.0)
    cam(275.6, LC('pantheon'), 0.0, 0.095, 345, 26, 35, 3.0)
    # --- 800 Christmas Day in old St Peter's
    cam(281.6, LC('stpeter_old'), 0.0, 0.13, 80, 26, 35, 3.2)
    cam(284.2, LC('stpeter_old'), 0.0, 0.115, 100, 30, 35, 3.4)
    # --- 848 the Leonine Wall closes round the Vatican
    cam(287.4, LL(41.9030, 12.4580), 0.0, 0.36, 120, 46, 32, 6.0)
    cam(290.6, LL(41.9030, 12.4580), 0.0, 0.34, 140, 48, 32, 6.0)
    # --- c. 1100 towers rise in the ruins (GoT move back over the river)
    rise_turn(291.0, 295.6, LL(41.9030, 12.4580), LL(41.8950, 12.4800), 140, 200, height=0.9, lens=30)
    cam(296.4, LL(41.8950, 12.4800), 0.0, 0.30, 200, 36, 32, 5.0)
    cam(299.0, LL(41.8930, 12.4870), 0.0, 0.28, 215, 38, 32, 5.0)
    # --- c. 1277 the covered walkway along the wall to the castle
    cam(303.6, LC('passetto'), 0.0, 0.13, 200, 26, 35, 3.6)
    cam(305.4, LC('passetto'), 0.0, 0.12, 225, 28, 35, 3.6)
    # --- the cow field: the buried Forum
    cam(310.2, LC('cowfield'), 0.0, 0.11, 30, 26, 35, 3.4)
    cam(313.2, LC('cowfield'), 0.0, 0.12, 50, 30, 35, 3.4)
    # --- 1309-1377 the empty city; the 1349 earthquake at the Colosseum
    cam(317.0, V_COL, 0.006, 0.17, 0, 24, 35, 4.0)
    cam(321.8, V_COL, 0.006, 0.16, 25, 26, 35, 4.0)
    # --- 1453 water returns to Trevi
    cam(327.0, LC('trevi'), 0.0, 0.075, 0, 30, 35, 3.0)
    cam(329.4, LC('trevi'), 0.0, 0.085, 15, 34, 35, 3.0)
    rise_turn(329.6, 334.8, LC('trevi'), LC('sistine'), 15, 60, height=0.95, lens=30)
    # --- 1473 the Sistine Chapel: in, straight down through the roof line, out
    cam(335.6, LC('sistine'), 0.0, 0.09, 60, 26, 35, 3.2)
    cam(338.4, LC('sistine'), 0.0, 0.075, 80, 82, 35, 3.6)
    cam(341.0, LC('sistine'), 0.0, 0.15, 110, 58, 35, 4.0)
    # --- 1506 the new St Peter's: the piers go up inside the old basilica
    cam(343.8, LC('stpeter_piers'), 0.0, 0.19, 130, 34, 35, 4.0)
    cam(349.8, LC('stpeter_piers'), 0.0, 0.18, 150, 30, 35, 4.0)
    # --- 1527 the escape along the walkway
    cam(354.0, LC('passetto'), 0.0, 0.10, 180, 34, 35, 3.2)
    cam(357.2, LC('passetto'), 0.0, 0.10, 165, 34, 35, 3.2)
    # --- 1538 the Capitoline (GoT move across the river)
    rise_turn(357.4, 362.0, LC('passetto'), LC('capitoline'), 165, 238, height=0.85, lens=30)
    cam(362.8, LC('capitoline'), 0.0, 0.075, 238, 26, 35, 3.0)
    cam(366.0, LC('capitoline'), 0.0, 0.085, 250, 30, 35, 3.0)
    # --- 1585 Sixtus V's straight streets, seen from straight above
    cam(369.6, LL(41.8985, 12.4930), 0.0, 0.52, 250, 78, 30, 10.0)
    cam(373.4, LL(41.8975, 12.4910), 0.0, 0.50, 270, 80, 30, 10.0)
    # --- 1586 the obelisk showpiece: lowered, rolled across, raised before St Peter's
    cam(379.4, LC('obelisk_old'), 0.0, 0.15, 60, 24, 35, 3.6)
    cam(382.8, LL(41.9019, 12.4560), 0.004, 0.16, 75, 28, 35, 4.0)
    cam(386.6, LC('obelisk_new'), 0.0, 0.11, 95, 16, 35, 3.4)
    # --- 1590 the dome closes: a crane up the drum
    cam(390.6, LC('stpeter_dome'), 0.0, 0.17, 105, 14, 35, 4.0)
    cam(396.2, LC('stpeter_dome'), 0.0, 0.18, 120, 32, 35, 4.0)
    # --- 1614 the nave and façade
    cam(400.4, LC('stpeter_facade'), 0.0, 0.18, 90, 24, 35, 4.0)
    cam(402.6, LC('stpeter_facade'), 0.0, 0.20, 80, 28, 35, 4.0)
    # --- 1651 Navona: down onto the fountain, then ease to a high three-quarter
    cam(407.6, LC('navona'), 0.0, 0.12, 40, 76, 35, 3.8)
    cam(411.4, LC('navona'), 0.0, 0.11, 70, 50, 35, 3.6)
    # --- 1656-1667 the colonnade showpiece
    cam(415.2, LC('colonnade'), 0.0, 0.22, 90, 36, 32, 4.5)
    cam(419.0, LC('colonnade'), 0.0, 0.17, 62, 30, 32, 4.5)
    cam(423.2, LC('colonnade'), 0.0, 0.24, 80, 58, 32, 5.0)
    # --- 1725 the Spanish Steps; 1762 the Trevi Fountain (GoT move)
    rise_turn(423.6, 427.6, LC('colonnade'), LC('spanish_steps'), 80, 250, height=1.0, lens=30)
    cam(428.4, LC('spanish_steps'), 0.0, 0.095, 250, 32, 35, 3.2)       # high enough to see the name over the roofs
    cam(430.0, LC('spanish_steps'), 0.0, 0.10, 240, 35, 35, 3.2)
    cam(433.0, LC('trevi'), 0.0, 0.08, 0, 26, 35, 3.0)
    # --- 1870 the breach by Porta Pia
    cam(438.2, LC('breach'), 0.0, 0.14, 135, 30, 35, 3.6)
    cam(442.6, LC('breach'), 0.0, 0.13, 115, 28, 35, 3.6)
    # --- 1876 the embankments
    cam(447.4, LL(41.8960, 12.4660), 0.0, 0.24, 110, 36, 32, 4.5)
    cam(451.2, LL(41.8917, 12.4716), 0.0, 0.22, 130, 34, 32, 4.5)
    # --- 1904 the Great Synagogue
    cam(455.0, LC('synagogue'), 0.0, 0.085, 337, 24, 35, 3.2)
    cam(458.4, LC('synagogue'), 0.0, 0.09, 320, 26, 35, 3.2)
    # --- 1911 the Vittoriano: a low crane that eases right to take in its name, set on the ground to the west
    #     (Trajan's Forum and the Piazza Venezia roads leave no room in front)
    cam(461.8, LC('vittoriano'), 0.0, 0.15, 175, 14, 35, 3.6)
    cam(466.0, LL(41.89520, 12.48221), 0.006, 0.20, 195, 40, 35, 3.8)     # high enough to see it over the blocks
    # --- 1929 Vatican City and the new avenue to St Peter's (GoT move)
    rise_turn(466.4, 470.2, LC('vittoriano'), LL(41.9030, 12.4540), 190, 150, height=1.0, lens=30)
    cam(470.8, LL(41.9030, 12.4540), 0.0, 0.36, 150, 50, 32, 6.0)
    cam(473.4, LC('conciliazione'), 0.0, 0.30, 120, 44, 32, 5.0)
    # --- 1932 the avenue to the Colosseum
    cam(477.6, LC('avenue'), 0.0, 0.21, 300, 40, 32, 4.5)
    cam(481.4, LC('avenue'), 0.0, 0.19, 315, 38, 32, 4.5)
    # --- 4 June 1944
    cam(484.0, LL(41.8915, 12.4935), 0.0, 0.17, 140, 30, 35, 4.0)
    cam(489.0, LC('avenue'), 0.0, 0.15, 305, 30, 35, 3.8)
    # --- the 1950s: scooters on the avenue, a film crew at Trevi
    cam(491.6, LC('avenue'), 0.0, 0.13, 330, 26, 35, 3.6)
    cam(496.8, LC('trevi'), 0.0, 0.08, 0, 38, 35, 3.0)
    # --- 1957 the treaty on the Capitoline
    cam(501.4, LC('capitoline'), 0.0, 0.075, 238, 28, 35, 3.0)
    cam(503.4, LC('capitoline'), 0.0, 0.08, 225, 30, 35, 3.0)
    # --- 1960 the marathon by torchlight
    cam(506.6, LL(41.8858, 12.4900), 0.0, 0.12, 300, 26, 35, 3.6)     # the torchlit road from Porta Capena
    cam(509.6, LL(41.8893, 12.4906), 0.0, 0.10, 345, 22, 35, 3.4)     # behind the runners: the Arch of Constantine, the Colosseum
    cam(511.0, LL(41.8895, 12.4906), 0.0, 0.15, 352, 32, 35, 4.0)     # ease up and back before the climb
    # --- 2000 · 2025 the square full of pilgrims; white smoke
    cam(515.8, LC('colonnade'), 0.0, 0.24, 90, 38, 32, 5.0)
    cam(518.6, LC('sistine'), 0.002, 0.22, 100, 30, 35, 4.5)
    # --- TODAY coins in the Trevi Fountain (GoT move)
    rise_turn(519.0, 524.0, LC('sistine'), LC('trevi'), 100, 0, height=0.95, lens=30)
    cam(524.8, LC('trevi'), 0.0, 0.07, 0, 36, 35, 3.0)
    cam(526.6, LC('trevi'), 0.0, 0.075, 12, 38, 35, 3.0)
    # --- the night tour: one slow glide west from the fountain over the lit Pantheon and Piazza Navona to the
    #     castle on the river, with St Peter's beyond; then a high glide back east to the floodlit Colosseum
    cam(530.6, ('xy', -0.11, 0.40), 0.0, 0.17, 40, 36, 32, 4.5)
    cam(535.0, LC('pantheon'), 0.0, 0.13, 70, 32, 35, 4.0)
    cam(539.4, LC('navona'), 0.0, 0.15, 85, 33, 35, 4.0)
    cam(543.8, ('xy', -0.60, 0.47), 0.0, 0.22, 95, 28, 32, 4.5)
    cam(546.2, ('xy', -0.66, 0.47), 0.0, 0.23, 100, 27, 32, 4.5)
    rise_turn(546.6, 552.8, ('xy', -0.66, 0.47), V_COL, 100, 165, height=0.95, lens=30)
    cam(553.6, V_COL, 0.0, 0.19, 165, 32, 35, 4.5)
    cam(558.8, V_COL, 0.0, 0.17, 192, 29, 35, 4.2)
    # --- the finale: rise from the Colosseum to top-down over the centre, turn, and pull out past the dial
    cam(561.4, ('xy', 0.11, 0.05), 0.0, 0.50, 215, 55, 30, 8.0)
    cam(566.0, V_CENTRE, 0.0, 1.0, 250, 82, 30, 12.0)
    cam(571.0, V_CENTRE, 0.0, 1.30, 308, 70, 30, 12.0)
    cam(574.0, ('xy', -0.03, -0.42), 0.0, 1.0, 330, 46, 31, 9.0)
    cam(577.0, ODO_T, 0.0, 0.60, -30, 24, 32, 6.0)
    cam(581.0, C0, 0.0, 3.6, -36, 12, 26, 6.0)
    cam(587.0, C0, 0.0, 6.2, -48, 8.5, 24, 6.3)

# ---------------------------------------------------------------- the night tour's floodlights
# Warm spots come on round each monument as the camera reaches it, and stay on until first light.
FLOODS = [  # (time on, target, radius in model metres)
    (527.8, LC('trevi'), 0.025), (531.2, LC('pantheon'), 0.035), (535.6, LC('navona'), 0.05),
    (540.0, LC('castel_angel'), 0.04), (542.2, LC('stpeter_dome'), 0.09), (550.4, V_COL, 0.075),
]
FLOOD_COL = (1.0, 0.80, 0.56)

def _river_dist(x, y):
    """distance (real metres) from a point to the Tiber's centre line"""
    best = 1e9
    for path in RIVER_PATHS.values():
        for q in path[::3]:
            best = min(best, (q[0] - x) ** 2 + (q[1] - y) ** 2)
    return best ** 0.5

def build_floodlights():
    c = coll('Camera_Lights')
    n = F(DURATION)
    for i, (t_on, tgt, R) in enumerate(FLOODS):
        p = _target_pos(tgt, 0.0)
        for j, th in enumerate((35.0, 155.0, 275.0)):
            for turn in range(6):                      # never stand a lamp over the river (it lights the water)
                a = radians(th + 17 * i + 20 * turn)
                pos = p + Vector((1.3 * R * cos(a), 1.3 * R * sin(a), 0.9 * R))     # high, so no surface is in the near field
                if _river_dist(pos.x / K, pos.y / K) > 70.0: break
            ld = bpy.data.lights.new('Flood_%d_%d' % (i, j), 'SPOT')
            ld.spot_size = radians(52); ld.spot_blend = 0.6
            ld.shadow_soft_size = R * 0.06
            ld.color = FLOOD_COL
            lo = bpy.data.objects.new(ld.name, ld); c.objects.link(lo)
            lo.location = pos
            lo.visible_camera = False; lo.visible_glossy = False
            lo.rotation_mode = 'QUATERNION'
            lo.rotation_quaternion = (p - pos).to_track_quat('-Z', 'Y')
            E = 50.0 * R * R
            ts = t_on + 0.35 * j
            for fr, v in ((1, 0.0), (F(ts), 0.0), (F(ts + 1.2), E), (F(T['finale'] + 1.5), E), (F(T['finale'] + 6.0), 0.0)):
                key(ld, 'energy', max(1, min(n, fr)), v)
    print('[light] floodlights', len(FLOODS) * 3)

FINAL_STEPS.append(build_floodlights)
