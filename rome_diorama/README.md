# Rome diorama (work in progress)

Backup of the Rome film's working sources. Large inputs are not stored here and are re-downloaded by the scripts:
- Terrain: a bare-earth elevation model of the 1-degree tile N41 E012, cut to the board (see `prep/geo_prep.py`).
- River and island outlines: OpenStreetMap (© OpenStreetMap contributors, ODbL), fetched with `geo/fetch_tiles.py`.
- Room photographs (CC0, Poly Haven): `sepulchral_chapel_rotunda` by Andreas Mischok, `vestibule` by Sergej Majboroda.

`look_test/lt_room.py` builds the board of laser-cut contour plates, the Tiber in resin, the frame, the table and the room
(the photograph projected onto a floor and walls that only the camera sees), then renders one still:

    blender -b --factory-startup -P look_test/lt_room.py -- rotunda wide2 960 540 24 out.png

The film itself is built from `proj/src/NN_*.py` (`proj/build.py` joins them into `rome_diorama.py`); `deliver/README.md`
describes the render kit. `hdri/retouch.py` removes a fire extinguisher from the rotunda photograph (Blender + numpy):

    blender -b --factory-startup --python-exit-code 1 -P hdri/retouch.py -- sepulchral_chapel_rotunda_4k.hdr room_rotunda_4k.hdr
