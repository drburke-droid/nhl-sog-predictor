"""write the fabric embed as a source module of the Blender project"""
D = '/tmp/claude-0/-home-user-nhl-sog-predictor/d4a7c8bb-9b24-560f-a740-0b8dec3de257/scratchpad/rome/'
b = open(D + 'prep/fabric_embed.txt').read()
lines = [b[i:i + 120] for i in range(0, len(b), 120)]
with open(D + 'proj/src/29_fabric_data.py', 'w') as f:
    f.write('# =====================================================================\n')
    f.write('#  CITY FABRIC DATA (prep/fabric_prep.py): OSM footprints (ODbL, (c) OpenStreetMap contributors) with\n')
    f.write('#  their lives through the ages, the lost quarters, and the ancient houses and medieval towers.\n')
    f.write('# =====================================================================\n')
    f.write('FABRIC_B64 = (\n')
    for l in lines: f.write("    '%s'\n" % l)
    f.write(')\n')
print(len(lines), 'lines')
