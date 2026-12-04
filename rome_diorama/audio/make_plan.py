"""Rome score: one ElevenLabs composition plan, one section per chapter, timed to the film (587 s)."""
import json
COMMON_POS = ['instrumental', 'orchestral', 'original cinematic score', 'great production quality']
COMMON_NEG = ['vocals', 'singing', 'choir', 'lyrics', 'spoken word', 'pop', 'EDM', 'electric guitar', 'drum kit',
              'quoting national anthems, famous TV or film themes, or well-known Italian songs']
S = [  # (start, end, title, styles, extra negatives)
    (0, 11, 'Clockwork Overture', ['clockwork ticking percussion', 'brass gears turning', 'low cello drone', 'quiet echoing domed room',
                                   'mysterious, opening up', 'audible from the first second', 'soft timpani swell at the end'], []),
    (11, 33, 'The Seven Hills', ['ancient pastoral', 'reed pipe melody over plucked lyre', 'warm low strings', 'river and morning light',
                                 'a legend beginning'], ['march', 'triumphant']),
    (33, 60, 'The Republic', ['noble and measured', 'stately low brass', 'steady string pulse', 'civic dignity',
                              'a hushed grey passage two thirds through', 'resolve returns at the end'], ['battle']),
    (60, 96, 'Roads and the Sea', ['forward momentum', 'striding ostinato in the strings', 'horn calls', 'the map spreading',
                                   'grows broader and grander', 'darkens to a quiet, uneasy close in the last six seconds'], []),
    (96, 126, 'Marble', ['golden and majestic', 'warm brass chorale', 'harp arpeggios', 'gleaming, confident',
                         'an aqueduct theme striding in near the end'], ['dark']),
    (126, 136, 'The Fire', ['solemn night', 'low drums and deep strings', 'smouldering, restrained', 'not violent',
                            'turns to a fragile dawn at the end'], ['action', 'epic battle']),
    (136, 168, 'The Colosseum', ['a building theme', 'rising ostinato like stones being set', 'growing crescendo',
                                 'festive frame drums and bright brass for the games in the second half', 'celebratory'], ['dark']),
    (168, 228, 'The Height of Empire', ['grand and spacious', 'awe-struck sustained strings under a dome', 'noble horn melody',
                                        'a galloping rhythm for chariot races in the last third', 'warm afternoon ending'], ['dark']),
    (228, 250, 'Walls and a New Faith', ['sturdy, defensive rhythm', 'brick-by-brick ostinato', 'then a solemn brass chorale',
                                         'reverent, luminous'], ['battle']),
    (250, 272, 'The Fall', ['sparse and mournful', 'solo cello', 'grey haze', 'long silences between phrases',
                            'a distant tolling bell', 'slow, quiet'], ['action', 'battle', 'triumphant']),
    (272, 325, 'The Middle Ages', ['modal melody like plainchant played on viola and recorder', 'church bells far away',
                                   'a moonlit nocturne in the middle', 'a gentle pastoral passage for a cow field', 'humble, contemplative'],
     ['triumphant', 'march']),
    (325, 352, 'Rebirth', ['renaissance colour', 'lute and harpsichord with strings', 'flowing water', 'bright and hopeful',
                           'wonder at painted ceilings', 'grand foundation stone at the end'], ['dark']),
    (352, 389, 'Sack and Renewal', ['a brief tense grey opening', 'then a working rhythm of ropes and winches',
                                    'building, effortful, many hands', 'a triumphant lift at the very end'], ['battle']),
    (389, 435, 'The Baroque', ['ornate and grand', 'baroque strings and harpsichord', 'sparkling fountains', 'a sweeping embrace',
                               'golden hour warmth at the end'], ['dark']),
    (435, 482, 'Capital of Italy', ['nineteenth-century romantic orchestra', 'a restrained, dignified march at the start',
                                    'flowing river strings', 'a warm, tender passage', 'stately white marble grandeur',
                                    'neutral, cool and sober in the last ten seconds'], ['triumphal fanfare', 'military anthem']),
    (482, 527, 'Modern Rome', ['a grey hush that brightens into hope', 'light-hearted 1950s colour with mandolin and pizzicato',
                               'warm optimism', 'a torchlit night pulse', 'bells and a joyful crowd feeling at the end'], ['dark']),
    (527, 560, 'Nocturne', ['a magical night', 'celesta and harp over soft strings', 'lights coming on one by one',
                            'tender and wondrous', 'slow'], ['action', 'dark']),
    (560, 587, 'The Eternal City', ['the main theme in full', 'rising at dawn', 'grand and warm', 'then settles',
                                    'clockwork ticking returns and winds down', 'a final soft chord that rings out and ends'], []),
]
assert S[0][0] == 0 and S[-1][1] == 587 and all(a[1] == b[0] for a, b in zip(S, S[1:]))
chunks = []
for a, b, title, pos, neg in S:
    chunks.append(dict(text='[%s]\n{instrumental}' % title, duration_ms=int(round((b - a) * 1000)),
                       positive_styles=pos + COMMON_POS, negative_styles=COMMON_NEG + neg,
                       context_adherence='high' if a == 0 else 'medium'))
plan = dict(composition_plan=dict(chunks=chunks), model_id='music_v2_5', seed=753)
json.dump(plan, open('music_plan_rome.json', 'w'), indent=1, ensure_ascii=False)
print(len(chunks), sum(c['duration_ms'] for c in chunks) / 1000.0, 's')
