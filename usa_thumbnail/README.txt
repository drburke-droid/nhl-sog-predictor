USA diorama - YouTube thumbnails (title-card homage)

Three versions, each 1280 x 720 (the size YouTube asks for, under 2 MB) plus a 1920 x 1080 copy:
  usa_thumbnail_A_straight.jpg   the title band straight across, in front of the sun and astrolabe rings
  usa_thumbnail_B_spin.jpg       the band tilted as if it has begun to spin; the rings are motion-blurred
  usa_thumbnail_C_diorama.jpg    the sun and band above the film's own board: the Mall in Washington
                                 (Capitol, Washington Monument), with New York's towers behind

The look borrows the style of a famous fantasy-TV title card (a carved bronze band with the title, in front
of a blazing sun inside astrolabe rings) without its name, logo, house sigils or font.
The band carries American icons: locomotive, wagon, Liberty Bell, eagle | Statue of Liberty, Capitol,
Empire State Building, Saturn V, Golden Gate Bridge. The face-on ring is engraved with the Great Seal
mottoes (E PLURIBUS UNUM, ANNUIT COEPTIS, NOVUS ORDO SECLORUM, MDCCLXXVI).

Rebuild (Blender 5.3, Python 3 with numpy + Pillow), from this folder:
  python3 relief.py ; python3 make_grid.py                            -> the carved band (band_height.png, h_grid.npy)
  A: blender -b --factory-startup -P scene.py -- A 1920 1080 128 ; python3 post.py A A.jpg 1280 720
  B: TH_ROLL=-12 TH_PITCH=4.5 TH_SPIN=2 TH_SHIFTY=-0.05 blender -b --factory-startup -P scene.py -- B 1920 1080 128
     TH_RAYS=0.6 python3 post.py B B.jpg 1280 720
  C: TH_TRANSP=1 TH_LENS=28 TH_SHIFTY=-0.085 blender -b --factory-startup -P scene.py -- C 1920 1080 128
     the board, from the film scene (the v13 build, frame 18063):
     DIO_FRAME=18063 DIO_T=Washington,0,0,0 DIO_DIST=0.30 DIO_AZ=-60 DIO_EL=20 DIO_LENS=32 DIO_SHIFTY=0.25 \
     DIO_SUN_AZ=138 DIO_SUN_EL=16 DIO_SUN_COL=1.0,0.72,0.42 DIO_SUN_E=5 DIO_SKY=0.5 \
       blender -b <film .blend> -P render_dio.py -- D_board 1920 1080 48
     RAYS_ON_BOARD=0.82 python3 comp_dio.py C D_board.png C.jpg 1280 720
Each render takes 2-8 minutes on 4 CPU cores. Fonts come from ../usa_final_4k/fonts (Cinzel, OFL).
