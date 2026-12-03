Canada diorama - YouTube thumbnails (title-card homage)

Three versions, each 1280 x 720 (the size YouTube asks for, under 2 MB) plus a 1920 x 1080 copy:
  canada_thumbnail_A_straight.jpg   the title band straight across, in front of the sun and astrolabe rings
  canada_thumbnail_B_spin.jpg       the band tilted as if it has begun to spin; the rings are motion-blurred
  canada_thumbnail_C_diorama.jpg    the sun and band above the film's own board: the Chateau Frontenac at
                                    Quebec City, with the Maritimes and the Atlantic beyond

Same look as the USA set (usa_thumbnail/), which holds the shared scripts. The band carries Canadian icons
between maple leaves: schooner, steam locomotive, canoe with three paddlers, beaver | Peace Tower,
railway chateau, CN Tower, crossed hockey sticks and puck, lighthouse. The face-on ring is engraved
A MARI USQUE AD MARE · DESIDERANTES MELIOREM PATRIAM · MDCCCLXVII.
No Game of Thrones name, logo, house sigils or font in the images.

Rebuild (Blender 5.3, Python 3 with numpy + Pillow). U = ../usa_thumbnail, run from this folder:
  python3 relief_ca.py                                              -> band_height.png, band_mask.png
  cp $U/make_grid.py . ; python3 make_grid.py                       -> h_grid.npy (make_grid works on its own folder)
  export TH_FONTS=../usa_final_4k/fonts TH_BAND_DIR=$PWD TH_TITLE=CANADA TH_SUB="FROM SEA TO SEA" \
         TH_TRACK=1.5 TH_CAP=0.78 TH_SUBW=3.2 \
         TH_MOTTO="A MARI USQUE AD MARE · DESIDERANTES MELIOREM PATRIAM · MDCCCLXVII · "
  A: blender -b --factory-startup -P $U/scene.py -- A 1920 1080 128 ; python3 $U/post.py A A.jpg 1280 720
  B: TH_ROLL=-12 TH_PITCH=4.5 TH_SPIN=2 TH_SHIFTY=-0.05 blender -b --factory-startup -P $U/scene.py -- B 1920 1080 128
     TH_RAYS=0.6 python3 $U/post.py B B.jpg 1280 720
  C: TH_TRANSP=1 TH_LENS=28 TH_SHIFTY=-0.085 blender -b --factory-startup -P $U/scene.py -- C 1920 1080 128
     the board, from the delivered film scene canada_diorama.blend (frame 8800, the Ontario/Quebec tour):
     DIO_HIDE='Table,Jet_*' DIO_FRAME=8800 DIO_T=Hotel_Frontenac_hatch,0,0,0.02 DIO_DIST=0.40 DIO_AZ=-112 \
     DIO_EL=12 DIO_LENS=42 DIO_SHIFTY=0.16 DIO_SUN_AZ=108 DIO_SUN_EL=16 DIO_SUN_COL=1.0,0.72,0.42 \
     DIO_SUN_E=5 DIO_SKY=0.5 blender -b canada_diorama.blend -P $U/render_dio.py -- D_board 1920 1080 48
     RAYS_ON_BOARD=0.82 python3 $U/comp_dio.py C D_board.png C.jpg 1280 720
  feed preview: python3 $U/make_preview.py <package folder> pairs_ca.json
