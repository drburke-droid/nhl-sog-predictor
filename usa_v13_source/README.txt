UNITED STATES diorama - v13 source (the code and data that build usa_final_4k/usa_diorama.blend)

usa_v13_source.zip
  src/            the Blender Python modules (build.py joins them into one script)
  geo/ assets/ textures/ prep/   board geography, the Mount Rushmore scan, the room HDRI
  audio/*.py      the mixer (mix.py) and helpers; audio/sfx the sound effects
  fulltest.py     builds the scene headless:  blender -b --factory-startup -P fulltest.py -- --save out.blend
  final4k/        make_final_blend.py (pack + render preset) and the 4K bench/preset tools
  v13/            the scripts that compare two builds frame by frame and list the changed preview frames
Not included: the music stems (1.7 GB). The finished soundtrack is in usa_final_4k
(soundtrack.flac.001/.002) and the score alone can be remade only with the stems.
