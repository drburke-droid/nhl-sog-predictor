"""write the geography and stage embeds into the project's source modules"""
D = '/tmp/claude-0/-home-user-nhl-sog-predictor/d4a7c8bb-9b24-560f-a740-0b8dec3de257/scratchpad/rome/'
def block(name, b):
    return name + ' = (\n' + ''.join("    '%s'\n" % b[i:i + 120] for i in range(0, len(b), 120)) + ')\n'
src = open(D + 'proj/src/10_geo.py').read()
a = src.index('GEO_B64 = ('); z = src.index(')\n', a) + 2
src = src[:a] + block('GEO_B64', open(D + 'prep/geo_embed.txt').read()) + src[z:]
if 'STAGE_B64 = (' in src:
    a = src.index('STAGE_B64 = ('); z = src.index(')\n', a) + 2
    src = src[:a] + block('STAGE_B64', open(D + 'prep/stage_embed.txt').read()) + src[z:]
else:
    i = src.index('GEO = json.loads')
    src = src[:i] + block('STAGE_B64', open(D + 'prep/stage_embed.txt').read()) + src[i:]
open(D + 'proj/src/10_geo.py', 'w').write(src)
print('ok')
