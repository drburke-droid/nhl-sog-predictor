# Painted head portraits of NHL players

## What this is for

This is for a video: a race of the greatest NHL skater of each day, 1917 to now, shown as a vintage **tin table-hockey game**. Every player is a flat, lithographed tin figure on a rod. See `reference/tin_figure.png`.

Right now every figure has the same generic painted face. We need **one head per real player that clearly looks like him**. It will be pasted onto his figure's body, which is already painted with his team's jersey.

## What's in this zip

| Path | What it is |
|---|---|
| `players.csv` | One row per player, in order of first NHL season. It holds the NHL id, name, seasons, the kind of photo, a hair colour hint, notes, the input file and the output file name. |
| `aligned/<nhl_id>.jpg` | **The input to work from**: his NHL headshot, scaled and turned so that his eyes are level and sit at fixed points of a 512 × 512 frame. |
| `originals/<nhl_id>.png` | The NHL headshots as downloaded, for detail. Some are transparent cut-outs. |
| `sheets/portraits_*.jpg` | Every headshot on labelled contact sheets (50 per sheet), for an overview. |
| `reference/framing_guide.png` | Where the eyes, chin and top of the hair go in the 512 × 512 output. |
| `reference/framing_example_crosby.jpg` | The guide laid over one aligned input. |
| `reference/tin_figure.png` | A figure as it looks today, with the generic painted head that yours will replace. |

## What to make for each player (each row of `players.csv`)

1. **Start from his `input` file** (normally `aligned/<nhl_id>.jpg`).
2. **Make his head only.** That means face, ears and hair, ending at the jaw and chin. A short stub of neck under the chin is fine. Leave out:
   - jersey, collar, sweater, shoulders;
   - helmet, cap, visor;
   - background, text, logos.
3. **Output format:** PNG, **512 × 512**, **transparent background** (RGBA).
   - If you can't make it transparent, use a flat pure green `#00FF00` background with no shadow on it, and say that you did.
4. **Framing: keep the input's framing exactly.**
   - His eyes stay on the two points **(216, 230)** and **(296, 230)**, within about 6 px.
   - The head stays the same size as in the input: the chin lands around y 340–380, and the top of the hair around y 40–110.
   - Do not zoom, re-centre or crop. See `reference/framing_guide.png`.
5. **Pose:** facing the viewer straight on, with the head upright, eyes level and looking at the camera. If the photo shows him turned, bowed or in profile, turn him to face straight ahead and keep his likeness.
6. **Likeness comes first.**
   - Keep his face shape, jaw, nose, brows, eyes, ears, hairline and hairstyle, moustache or beard, and his expression from the photo.
   - Don't beautify, slim, de-age or modernise him. Keep his era's haircut.
7. **Colour:**
   - Colourise black-and-white and sepia photos with natural skin tones.
   - Use `hair_colour_hint` (a hex colour) when it is given. Otherwise judge from the photo: in black and white, dark grey hair is dark brown or black, and light grey hair is light brown or blond.
   - Keep colour photos' own skin and hair colours.
8. **Style: the same for every player, so they look like one set.**
   - A realistic painted portrait, like a carefully hand-painted figurine or a hand-tinted 1950s–60s hockey card.
   - True-to-life proportions, smooth skin with soft shading, light from the upper left, a crisp clean edge round the hair, and moderate contrast.
   - No harsh photographic shadows, film grain, blur, glow or drawn outline stroke.
   - *If the person you are working with asks for a different style, theirs wins.*
9. **Read the `notes` column.** It flags profile photos, turned heads and blond hair.
   - Two players have no photo at all: Odie Cleghorn `8445496` and Jimmy Herberts `8446785`. **Skip them** unless the person asks for stand-in faces.

## How to deliver

- Name each file **exactly** `<nhl_id>.png`, as in the `output_file` column. Use no other names.
- Work in batches of about 10, in order of `n`. After each batch, give back a zip named `faces_<first n>-<last n>.zip` holding that batch's PNGs. Carry on through **every** row of `players.csv`.
- Before a head goes into the zip, check that it:
  - is 512 × 512;
  - has a transparent background;
  - has the eyes on the guide points;
  - shows the head only;
  - faces forward;
  - looks like the man in the photo.
- With each zip, list any player you skipped or are unsure of, with the reason.
