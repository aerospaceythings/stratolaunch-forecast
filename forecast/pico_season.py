"""Season study for a round-the-world picoballoon from the launch site: when in the year is a lap most likely?

One launch a day (08:00 local) through five years of ERA5, each flown for 30 days at three float levels
(300/250/200 hPa, about 9/10.5/12 km). Result: data/pico_season.json, shown in the PICOBALLOON tab.

python -m forecast.pico_season          # needs CDSAPI_KEY (GitHub secret), like forecast.history
python -m forecast.pico_season --fake   # synthetic winds, for testing
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone, date
import numpy as np
import yaml

from . import pico

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, '.cache', 'pico_era5')
OUT = os.path.join(ROOT, 'data', 'pico_season.json')
LEVELS = [300, 250, 200]
TIMES = ['00:00', '06:00', '12:00', '18:00']
GRID = 1.5
NORTH = 30.0                         # southern hemisphere plus a margin into the northern tropics
DAYS = 30
DT_H = 1.0
REC_H = 6                            # track points kept every 6 h


def months(y0, y1):
    """(year, month) from Jan y0 to Jan y1+1: the last launches need 30 days of winds after them."""
    out = [(y, m) for y in range(y0, y1 + 1) for m in range(1, 13)]
    return out + [(y1 + 1, 1)]


def _npz(y, m):
    return os.path.join(CACHE, f'{y}{m:02d}.npz')


def fetch_month(c, y, m):
    """ERA5 u, v at LEVELS for one month -> .cache/pico_era5/YYYYMM.npz (float16, lat asc, lon 0..360)."""
    from .history import open_nc
    if os.path.exists(_npz(y, m)):
        return
    tmp = os.path.join(CACHE, f'tmp_{y}{m:02d}.nc')
    t0 = time.time()
    c.retrieve('reanalysis-era5-pressure-levels', {
        'product_type': ['reanalysis'], 'year': [str(y)], 'month': [f'{m:02d}'],
        'day': [f'{d:02d}' for d in range(1, 32)], 'time': TIMES, 'pressure_level': [str(L) for L in LEVELS],
        'variable': ['u_component_of_wind', 'v_component_of_wind'],
        'area': [NORTH, -180, -90, 180], 'grid': [GRID, GRID],
        'data_format': 'netcdf', 'download_format': 'unarchived'}, tmp)
    ds = open_nc(tmp).sel(level=LEVELS)
    g = pico.Grid(ds['lat'].values, ds['lon'].values)
    hours = (ds['time'].values - np.datetime64('1970-01-01T00:00')) / np.timedelta64(1, 'h')
    arr = lambda n: g.prep(ds[n].transpose('time', 'level', 'lat', 'lon').values).astype('f2')
    np.savez_compressed(_npz(y, m) + '.part.npz', hours=hours.astype('f8'), lats=g.lats, lons=g.lons,
                        u=arr('u'), v=arr('v'))
    os.replace(_npz(y, m) + '.part.npz', _npz(y, m))
    os.remove(tmp)
    print(f'  ERA5 {y}-{m:02d}: {time.time() - t0:.0f} s', flush=True)


def fetch_all(mm, workers=4):
    from .history import client
    os.makedirs(CACHE, exist_ok=True)
    todo = [(y, m) for y, m in mm if not os.path.exists(_npz(y, m))]
    print(f'ERA5: {len(mm) - len(todo)} months cached, {len(todo)} to download', flush=True)
    if not todo:
        return
    c = client()
    with ThreadPoolExecutor(workers) as ex:
        for f in [ex.submit(fetch_month, c, y, m) for y, m in todo]:
            f.result()


class Stream:
    """Winds through the whole period, month files loaded as the clock reaches them (two kept in memory)."""
    def __init__(self, mm):
        self.mm, self.cache = mm, {}
        first = np.load(_npz(*mm[0]))
        self.grid = pico.Grid(first['lats'], first['lons'])
        self.hours, self.where = [], []
        for k, ym in enumerate(mm):
            h = np.load(_npz(*ym))['hours']
            self.hours.extend(h); self.where.extend((k, i) for i in range(len(h)))
        self.hours = np.array(self.hours)

    def field(self, idx):
        k, i = self.where[idx]
        if k not in self.cache:
            if len(self.cache) >= 2:
                self.cache.pop(min(self.cache))
            z = np.load(_npz(*self.mm[k]))
            self.cache[k] = (z['u'].astype('f4'), z['v'].astype('f4'))
        u, v = self.cache[k]
        return u[i], v[i]

    def uv(self, t, lev, lat, lon):
        k = int(np.searchsorted(self.hours, t, side='right') - 1)
        k = min(max(k, 0), len(self.hours) - 2)
        w = (t - self.hours[k]) / (self.hours[k + 1] - self.hours[k])
        (u0, v0), (u1, v1) = self.field(k), self.field(k + 1)
        g = self.grid
        return ((1 - w) * g.interp(u0, lev, lat, lon) + w * g.interp(u1, lev, lat, lon),
                (1 - w) * g.interp(v0, lev, lat, lon) + w * g.interp(v1, lev, lat, lon))


def fly_all(W, site, first, last, launch_utc_h):
    """Every daily launch from first to last (dates), at each level. -> list of (date, level, track (N,2))."""
    hr = lambda d: (datetime(d.year, d.month, d.day, tzinfo=timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds() / 3600
    launches = []
    d = first
    while d <= last:
        for li, L in enumerate(LEVELS):
            launches.append((d, li, hr(d) + launch_utc_h))
        d += timedelta(days=1)
    n = len(launches)
    nrec = int(DAYS * 24 / REC_H) + 1
    tracks = np.full((n, nrec, 2), np.nan, 'f4')
    start = np.array([x[2] for x in launches]); lev = np.array([x[1] for x in launches])
    lat = np.full(n, site['lat'], 'f8'); lon = np.full(n, site['lon'] % 360, 'f8')
    t, t_end = start.min(), start.max() + DAYS * 24
    every = int(REC_H / DT_H)
    t0 = time.time()
    while t <= t_end + 1e-6:
        age = t - start
        on = (age >= -1e-6) & (age <= DAYS * 24 + 1e-6)
        rec = on & (np.abs(np.mod(age + 1e-6, REC_H)) < 1e-3)
        if rec.any():
            k = np.rint(age[rec] / REC_H).astype(int)
            tracks[np.nonzero(rec)[0], k, 0] = lat[rec]
            tracks[np.nonzero(rec)[0], k, 1] = lon[rec]
        if on.any():
            la, lo = pico.step(W.uv, t, lat[on], lon[on], lev[on], DT_H * 3600)
            lat[on], lon[on] = la, lo
        t += DT_H
    print(f'  {n} flights of {DAYS} days in {time.time() - t0:.0f} s', flush=True)
    return [(launches[i][0], LEVELS[launches[i][1]], tracks[i]) for i in range(n)]


def summarise(flights, site, years):
    rows, by = [], {}
    for d, L, tr in flights:
        m = pico.lap_metrics(tr, REC_H)
        rows.append([d.isoformat(), L, m['lap_days'], m['lap_frac'], m['tropics'], m['polar'], m['lat_min'], m['lat_max']])
        by.setdefault((L, d.month), []).append(m)
    months_out = {}
    for (L, mo), ms in sorted(by.items()):
        laps = np.array([x['lap_days'] for x in ms if x['lap_days'] is not None])
        q = lambda p: round(float(np.percentile(laps, p)), 1) if len(laps) else None
        months_out.setdefault(str(L), []).append(dict(
            month=mo, n=len(ms), lap16=round(float(np.mean([(x['lap_days'] or 99) <= 16 for x in ms])), 3),
            lap30=round(float(np.mean([x['lap_days'] is not None for x in ms])), 3),
            median=q(50), p25=q(25), p75=q(75),
            tropics=round(float(np.mean([x['tropics'] for x in ms])), 3),
            polar=round(float(np.mean([x['polar'] for x in ms])), 3),
            east=round(float(np.mean([x['east'] for x in ms])), 3)))
    samples = {}                                           # the 15th of every month, middle level: for the map
    for d, L, tr in flights:
        if d.day == 15 and L == 250:
            ok = tr[~np.isnan(tr[:, 0])]
            m = pico.lap_metrics(ok, REC_H)
            stop = len(ok) if m['lap_days'] is None else min(len(ok), int(m['lap_days'] * 24 / REC_H) + 2)
            samples.setdefault(str(d.month), []).append(dict(date=d.isoformat(), lap_days=m['lap_days'],
                                                              path=pico.thin(ok[:stop], 2)))
    return dict(made=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ'), site=site['name'],
                years=years, levels=LEVELS, days=DAYS, launch_local='08:00', grid_deg=GRID,
                level_km={'300': 9.2, '250': 10.4, '200': 11.8},
                columns=['date', 'level', 'lap_days', 'lap_frac', 'tropics', 'polar', 'lat_min', 'lat_max'],
                rows=rows, months=months_out, samples=samples)


def fake_months(mm):
    """Synthetic jet: westerly jet near 30-40 S, stronger in southern winter, a weak wave on top."""
    os.makedirs(CACHE, exist_ok=True)
    lats = np.arange(-90, NORTH + 0.01, GRID); lons = np.arange(0, 360, GRID)
    LA, LO = np.meshgrid(lats, lons, indexing='ij')
    for y, m in mm:
        if os.path.exists(_npz(y, m)):
            continue
        t0 = datetime(y, m, 1, tzinfo=timezone.utc)
        n = ((datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=timezone.utc) - t0).days) * 4
        hours = (t0 - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds() / 3600 + 6 * np.arange(n)
        U = np.zeros((n, 3, len(lats), len(lons)), 'f4'); V = np.zeros_like(U)
        for k, h in enumerate(hours):
            doy = (h / 24) % 365.25
            jet = 25 + 15 * np.cos(2 * np.pi * (doy - 196) / 365.25)            # max in mid July
            centre = -32 - 8 * np.cos(2 * np.pi * (doy - 196) / 365.25)
            base = jet * np.exp(-((LA - centre) / 12) ** 2) - 5 * np.exp(-((LA + 5) / 10) ** 2)
            wave = np.sin(np.radians(4 * LO) - h / 40)
            for li, s in enumerate([0.8, 1.0, 0.9]):
                U[k, li] = s * base; V[k, li] = 6 * s * wave * np.exp(-((LA - centre) / 15) ** 2)
        np.savez(_npz(y, m), hours=hours, lats=lats, lons=lons, u=U.astype('f2'), v=V.astype('f2'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fake', action='store_true')
    ap.add_argument('--years', default='2021-2025')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
    site = cfg['site']
    y0, y1 = map(int, a.years.split('-'))
    mm = months(y0, y1)
    if a.fake:
        global CACHE
        CACHE = os.path.join(ROOT, '.cache', 'pico_fake')
        fake_months(mm)
    else:
        fetch_all(mm)
    W = Stream(mm)
    flights = fly_all(W, site, date(y0, 1, 1), date(y1, 12, 31), launch_utc_h=0.0)   # 00 UTC = 08:00 AWST
    out = summarise(flights, site, [y0, y1])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    print(f'{OUT} written ({os.path.getsize(OUT) / 1e3:.0f} kB)')
    for L in ('250',):
        for r in out['months'][L]:
            print(f"  {L} hPa month {r['month']:2d}: lap in 16 d {r['lap16']:.0%}, in 30 d {r['lap30']:.0%}, "
                  f"median {r['median']} d, tropics {r['tropics']:.0%}, polar {r['polar']:.0%}")


if __name__ == '__main__':
    main()
