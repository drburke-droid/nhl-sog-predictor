Berlin diorama - YouTube thumbnails (title-card homage)

Three versions, each 1280 x 720 (the size YouTube asks for, under 2 MB) plus a 1920 x 1080 copy:
  berlin_thumbnail_A_straight.jpg   the title band straight across, in front of the sun and astrolabe rings
  berlin_thumbnail_B_spin.jpg       the band tilted as if it has begun to spin; the rings are motion-blurred
  berlin_thumbnail_C_diorama.jpg    the sun and band above the film's own board: the Brandenburg Gate behind
                                    the Wall, the Reichstag beside it and the TV Tower beyond (late 1970s)

Same look as the USA and Canada sets (usa_thumbnail/ holds the shared scripts). The band reads
BERLIN / EPICENTRE OF THE TWENTIETH CENTURY, the film's own title card. Its icons, between linden sprigs:
Brandenburg Gate, Victory Column, an Airlift plane dropping sweets on little parachutes, the Berlin bear |
TV Tower, Reichstag with its glass dome, the Wall with Berliners on top, a Trabant, the Oberbaum Bridge.
The face-on ring is engraved IX NOVEMBER MCMXVIII · XIII AUGUST MCMLXI · IX NOVEMBER MCMLXXXIX.
No Game of Thrones name, logo, house sigils or font in the images, and no Nazi symbols.

Rebuild (Blender 5.3, Python 3 with numpy + Pillow). U = ../usa_thumbnail, run from this folder:
  python3 relief_be.py . ; python3 make_grid.py                     -> band_height.png, band_mask.png, h_grid.npy
  export TH_FONTS=../usa_final_4k/fonts TH_BAND_DIR=$PWD TH_TITLE=BERLIN \
         TH_SUB="EPICENTRE OF THE TWENTIETH CENTURY" TH_TRACK=1.5 TH_CAP=0.78 TH_SUBW=6.2 TH_SUBTRACK=1.12 \
         TH_MOTTO="IX NOVEMBER MCMXVIII · XIII AUGUST MCMLXI · IX NOVEMBER MCMLXXXIX · "
  A: blender -b --factory-startup -P $U/scene.py -- A 1920 1080 128 ; python3 $U/post.py A A.jpg 1280 720
  B: TH_ROLL=-12 TH_PITCH=4.5 TH_SPIN=2 TH_SHIFTY=-0.05 blender -b --factory-startup -P $U/scene.py -- B 1920 1080 128
     TH_RAYS=0.6 python3 $U/post.py B B.jpg 1280 720
  C: TH_TRANSP=1 TH_LENS=28 TH_SHIFTY=-0.11 blender -b --factory-startup -P $U/scene.py -- C 1920 1080 128
     the board, from the delivered film scene berlin_diorama.blend:
     (frame 4571, the late 1970s; the white crosses by the Reichstag are left out)
     DIO_FRAME=4571 DIO_HIDE='Cross_*' DIO_T=Gate_root,0,0,0.01 DIO_DIST=0.11 DIO_AZ=-46 DIO_EL=9 DIO_LENS=24 \
     DIO_SHIFTY=0.06 DIO_DOF=1 DIO_FSTOP=20 DIO_SUN_AZ=110 DIO_SUN_EL=16 DIO_SUN_COL=1.0,0.72,0.42 DIO_SUN_E=5 DIO_SKY=0.5 \
       blender -b berlin_diorama.blend -P $U/render_dio.py -- D_board 1920 1080 64
     RAYS_ON_BOARD=0.82 python3 $U/comp_dio.py C D_board.png C.jpg 1280 720
  feed preview: python3 $U/make_preview.py <package folder> pairs_be.json
