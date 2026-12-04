"""Resample band_height.png to the band's vertex grid (h_grid.npy) for scene.py."""
import os
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
a = np.array(Image.open(os.path.join(HERE, 'band_height.png'))).astype(np.float32) / 65535.0
NU, NV = 3072, 384
g = np.array(Image.fromarray(a, mode='F').resize((NU + 1, NV + 1), Image.BILINEAR))[::-1].copy()   # row 0 = bottom
np.save(os.path.join(HERE, 'h_grid.npy'), g.astype(np.float32))
print('h_grid', g.shape)
