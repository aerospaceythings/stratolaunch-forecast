"""Offline test of forecast.pico_live: AWS fetches replaced by synthetic fields shaped like the real GRIB messages.

python -m tests.pico_fake      -> writes site/pico.json and prints the slot table
"""
import re
import numpy as np
from forecast import pico_live as P


def field(url, var, level):
    fine = 'gefs' in url
    d = 0.5 if fine else 1.0
    lats = np.arange(90, -90.001, -d); lons = np.arange(0, 360, d)
    LA, LO = np.meshgrid(lats, lons, indexing='ij')
    fh = int(re.search(r'\.f(\d{3})', url).group(1))
    mem = int(re.search(r'ge[cp](\d\d)', url).group(1)) if fine else 0
    jet = 28 + 2 * (mem - 15) / 15 - fh / 100                     # members differ a little, jet weakens in time
    centre = -38 + 0.02 * fh * np.sin(mem)
    if var == 'UGRD' and 'mb' in level:
        v = jet * np.exp(-((LA - centre) / 12) ** 2) - 5 * np.exp(-((LA + 5) / 10) ** 2)
    elif var == 'VGRD' and 'mb' in level:
        v = 7 * np.sin(np.radians(4 * LO) - fh / 30 - mem / 5) * np.exp(-((LA - centre) / 15) ** 2)
    elif var in ('UGRD', 'VGRD'):
        v = np.full_like(LA, 3.0 + (fh % 48) / 12)
    elif var == 'GUST':
        v = np.full_like(LA, 6.0 + (fh % 72) / 12)
    elif var == 'PRATE':
        v = np.full_like(LA, 0.0 if fh % 96 else 1e-4)
    elif var == 'CAPE':
        v = np.full_like(LA, 100.0)
    elif var == 'TMP':
        L = int(level.split()[0]); v = np.full_like(LA, 288 - 6.5 * (44.3 * (1 - (L / 1013.25) ** 0.19)))
    elif var == 'RH':
        v = np.full_like(LA, 70.0 + (20 if fh % 60 == 0 else 0))
    else:
        return None
    return lats, lons, v.astype('f4').ravel()


def fake_fetch(url, want):
    out = {}
    for var, level in want:
        f = field(url, var, level)
        if f:
            out[(var, level)] = f
    return out


P.fetch_fields = fake_fetch
P._exists = lambda url: True

if __name__ == '__main__':
    P.main()
