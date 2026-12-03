USA diorama - YouTube thumbnail (title-card homage)

usa_thumbnail.jpg       1280 x 720, the size YouTube asks for (under 2 MB)
usa_thumbnail_1920.jpg  1920 x 1080 version

The look borrows the style of a famous fantasy-TV title card (a carved bronze band with the title,
in front of a blazing sun inside astrolabe rings) without its name, logo or house sigils.
The band carries American icons: locomotive, wagon, Liberty Bell, eagle | Statue of Liberty,
Capitol, Empire State Building, Saturn V, Golden Gate Bridge. The face-on ring is engraved with the
Great Seal mottoes (E PLURIBUS UNUM, ANNUIT COEPTIS, NOVUS ORDO SECLORUM, MDCCLXXVI).

Rebuild (Blender 5.3, Python 3 with numpy + Pillow):
  python3 relief.py                       -> band_height.png, band_mask.png (the carved band)
  python3 make_grid.py                    -> h_grid.npy
  blender -b --factory-startup -P scene.py -- final 1920 1080 128     (about 2 min on 4 CPU cores)
  python3 post.py final usa_thumbnail.jpg 1280 720                    (glow, sun rays, vignette, grain)
Fonts come from ../usa_final_4k/fonts (Cinzel, OFL).
