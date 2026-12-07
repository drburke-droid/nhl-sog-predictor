# Repainting the bodies of the tin table-hockey players

## What this is

A film of the NHL's greatest players season by season, staged as a vintage tin table-hockey game.
Each player is a flat, lithographed tin figure.

The players' **heads are already painted**: realistic, hand-tinted portraits in the style of an old
hockey card (see `reference/painted_face_*.png`). The **bodies are drawn by a computer program**
(`reference/now_*.jpg`), and next to the faces they look flat and plasticky. We want the body
repainted by hand to the same standard as the faces.

We need only **two paintings**: the body from the front and from the back. We recolour them for
every team ourselves and add the stripes, numbers and names. So the paintings are in a plain
off-white kit, and all the detail has to be in the light and shade.

## What to make

| Paint over | Return as |
|---|---|
| `template_front.png` | `body_front.png` |
| `template_back.png` | `body_back.png` |

Both returned images are **1024 x 1536 PNG**, the same size as the templates.

## The rules

1. **Paint over the template, don't redraw it.** Keep the same pose, outline, proportions and
   position: every arm, leg, glove, skate and the stick stay exactly where they are. Don't re-pose,
   zoom, crop, re-frame, mirror or centre the figure. We lay your painting back on the figure
   pixel for pixel, so even a small shift shows.
2. **Keep the four black registration crosses** in the corners exactly where they are.
3. **Background: flat pure green `#00FF00`**, as in the template (or transparent). No floor, no
   shadow on the background, no tin plate, no frame, no text.
4. **The kit is plain off-white.** No team colours, stripes, numbers, letters, names, crests or
   logos. Show the materials through light and shade:
   - **sweater:** a heavy wool hockey sweater with the knit visible, folds and creases at the
     elbows, armpits, shoulders and waist, elbow pads showing through the sleeves, the V-neck
     collar as in the template;
   - **pants:** satin hockey pants with a soft sheen, the shape of the thigh and hip pads inside,
     a belt line, creases at the crotch;
   - **socks:** knit socks over shin pads, with the knee pads showing through.
5. **Gloves:** plain light-grey leather gauntlets with stitching and knuckle rolls. The hands
   stay closed round the stick where they are now.
6. **Skates:** keep their real colours: black leather boots, white laces, steel blades.
7. **Stick:** plain light wood. It crosses in front of the body exactly where it is, and the
   frame cuts it off at the lower right. Keep both.
8. **Head:** do **not** paint a head, face or hair. Leave the flat grey head shape exactly as it is
   (each player's own portrait goes there). Paint the neck and collar up to the grey shape and stop.
9. **Light** from the upper left, soft, as on the painted faces.
10. **Style:** a realistic painted illustration matching the faces (hand-tinted, an old hockey card).
    Not a cartoon, not a 3D render, not a photo, and no heavy black outlines. It should still read
    as a figure printed on a flat piece of tin, with no perspective change.
11. **The back** (`template_back.png`) is the same player seen from behind: the back of the sweater
    with no name or number, and the back of the head left grey.

## Before you return it, check

- Lay your painting over the template. The outline, limbs, gloves, skates, stick and grey head
  must all line up, and the crosses must be in place.
- No colours on the kit, and no text anywhere.
- The background is pure green (or transparent).
- The images are 1024 x 1536.

Optionally, add one extra image painted in team colours, e.g. Pittsburgh black and gold with no
number, named `example_front_colour.png`. It is only for checking the style, so its pose doesn't matter.

## In the zip

| | |
|---|---|
| `template_front.png`, `template_back.png` | the pose to paint over |
| `reference/now_<player>_front.jpg`, `_back.jpg` | six figures as they are printed now, in the same frame |
| `reference/painted_face_*.png` | the standard to match: three of the painted heads |
| `reference/body_model_parts.jpg` | the parts of the body, labelled |
| `reference/body_model_lineup.jpg` | six figures front and back as they are now |
| `template.json` | the template's frame (for our own use) |
