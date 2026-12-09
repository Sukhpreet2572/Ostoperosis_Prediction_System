"""Zoomed (2x) views with a 16-px coordinate grid, for placing reviewed boxes on markers the detector missed."""
import sys
import pandas as pd
from PIL import Image, ImageDraw
import common as K
from marker_masking import _font

ids = sys.argv[2].split(',')
sp = pd.read_csv(K.SPLIT_CSV).set_index('image_id')
Z, cols = 2, 4
f = _font(11)
tiles = []
for i in ids:
    im = Image.open(K.PRE / sp.loc[i, 'path_knee_crop']).convert('RGB').resize((224 * Z, 224 * Z), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for v in range(0, 225, 16):
        c = (0, 160, 255) if v % 64 == 0 else (0, 90, 140)
        d.line([(v * Z, 0), (v * Z, 224 * Z)], fill=c, width=1); d.line([(0, v * Z), (224 * Z, v * Z)], fill=c, width=1)
        if v % 32 == 0 and v < 224:
            d.text((v * Z + 2, 2), str(v), fill=(255, 255, 0), font=f); d.text((2, v * Z + 2), str(v), fill=(255, 255, 0), font=f)
    d.text((60, 224 * Z - 18), i, fill=(255, 80, 80), font=_font(16))
    tiles.append(im)
rows = (len(tiles) + cols - 1) // cols
S = Image.new('RGB', (cols * (224 * Z + 8), rows * (224 * Z + 8)), 'white')
for k, t in enumerate(tiles):
    S.paste(t, ((k % cols) * (224 * Z + 8), (k // cols) * (224 * Z + 8)))
S.save(K.MARK / f'zoom_{sys.argv[1]}.png')
