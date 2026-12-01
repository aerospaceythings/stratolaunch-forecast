"""ECMWF IFS (HRES) open data: a second model for the burst trajectories.

Open data (CC-BY-4.0): 0.25 deg, runs 00/12Z to 240 h (3-hourly to 144 h, then 6-hourly),
pressure levels 1000-50 hPa (+10 hPa). Only the levels up to 50 hPa (~20 km) are used; above that the
trajectory blends into GFS (see model.Blend), because the open data has no levels between 50 and 10 hPa.

Downloads go through ECMWF's `ecmwf-opendata` client, which fetches only the requested fields (byte ranges).
Each field is global, so it is cropped to the forecast box right away and kept in .cache/ecmwf/<run>.npz;
later runs of the daily job reuse it until ECMWF publishes a new run.
"""
import glob, json, os, time
from datetime import datetime, timedelta, timezone
import numpy as np

LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PARAMS = ['u', 'v', 'gh']


def available_steps():
    return list(range(0, 145, 3)) + list(range(150, 241, 6))


def latest_cycle(source='aws'):
    """Newest 00/12Z HRES run whose last step (240 h) is published."""
    from ecmwf.opendata import Client
    d = Client(source=source).latest(stream='oper', type='fc', step=240, param='gh', levelist=500)
    return d.replace(tzinfo=timezone.utc)


def steps_for(windows_h):
    """ECMWF steps that bracket each flight window [t0, t1] (hours since the ECMWF run)."""
    av = available_steps()
    need = set()
    for t0, t1 in windows_h:
        if t0 < 0 or t1 > av[-1]:
            continue
        lo = max(s for s in av if s <= t0)
        hi = min(s for s in av if s >= t1)
        need.update(s for s in av if lo <= s <= hi)
    return sorted(need)


def _crop(path, box):
    """-> {step: (lats asc, lons, {(param, level): field})} for one downloaded GRIB file."""
    import pygrib
    out = {}
    with pygrib.open(path) as g:
        for m in g:
            if m.shortName not in PARAMS or int(m.level) not in LEVELS:
                continue
            vals, la, lo = m.data(lat1=box['south'] - 0.5, lat2=box['north'] + 0.5,
                                  lon1=box['west'] - 0.5, lon2=box['east'] + 0.5)
            lats, lons = la[:, 0], lo[0, :]
            vals = np.asarray(vals, 'f4')
            if lats[0] > lats[-1]:
                lats, vals = lats[::-1], vals[::-1, :]
            st = int(m.step) if hasattr(m, 'step') else int(m.endStep)
            out.setdefault(st, (lats, lons, {}))[2][(m.shortName, int(m.level))] = vals
    return out


def download(cycle, steps, box, cache_dir, source='aws', offline=False):
    """Cropped u, v, gh for the requested steps. -> lats, lons, levels (hPa, descending pressure),
    {step: (U, V, GH)} each (L, ny, nx). Steps already in the cache are not downloaded again."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = cycle.strftime('%Y%m%d%H')
    for f in glob.glob(os.path.join(cache_dir, '*.npz')):               # keep only the current run
        if tag not in os.path.basename(f):
            os.remove(f)
    npz = os.path.join(cache_dir, f'{tag}.npz')
    have = dict(np.load(npz)) if os.path.exists(npz) else {}
    missing = [s for s in steps if f'u_{s}' not in have]
    if missing and not offline:
        from ecmwf.opendata import Client
        c = Client(source=source)
        tmp = os.path.join(cache_dir, f'tmp_{tag}.grib2')
        for k in range(0, len(missing), 8):                             # a few steps per request
            chunk = missing[k:k + 8]
            t0 = time.time()
            for attempt in range(3):
                try:
                    c.retrieve(date=cycle.strftime('%Y%m%d'), time=cycle.hour, stream='oper', type='fc',
                               step=chunk, levtype='pl', levelist=LEVELS, param=PARAMS, target=tmp)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    print(f'  ECMWF download retry ({e})')
                    time.sleep(10 * (attempt + 1))
            print(f'  ECMWF steps {chunk[0]}-{chunk[-1]} h fetched in {time.time() - t0:.0f} s', flush=True)
            t0 = time.time()
            for st, (lats, lons, f) in _crop(tmp, box).items():
                have['lats'], have['lons'] = lats, lons
                for p in PARAMS:
                    have[f'{p}_{st}'] = np.stack([f[(p, L)] for L in LEVELS])
            mb = os.path.getsize(tmp) / 1e6
            os.remove(tmp)
            np.savez_compressed(npz, **have)                              # keep progress if a later chunk fails
            print(f'  ECMWF steps {chunk[0]}-{chunk[-1]} h: {mb:.0f} MB, cropped in {time.time() - t0:.0f} s', flush=True)
    got = {s: (have[f'u_{s}'], have[f'v_{s}'], have[f'gh_{s}']) for s in steps if f'u_{s}' in have}
    if not got:
        return None
    return have['lats'], have['lons'], np.array(LEVELS), got


def _prefetch(gfs_cycle_iso, windows, box, cache_dir, source, meta_path):
    """Child process: find the newest run, work out the steps, download. Writes meta_path when it knows the run."""
    t0 = time.time()
    print('  ECMWF: looking for the newest run...', flush=True)
    cyc = latest_cycle(source)
    gfs_cycle = datetime.fromisoformat(gfs_cycle_iso)
    off = (gfs_cycle - cyc).total_seconds() / 3600
    steps = steps_for([(a + off, b + off) for a, b in windows])
    with open(meta_path, 'w') as f:
        json.dump(dict(cycle=cyc.isoformat(), steps=steps, off=off), f)
    print(f'  ECMWF run {cyc:%Y-%m-%d %HZ} found in {time.time() - t0:.0f} s; {len(steps)} steps needed', flush=True)
    download(cyc, steps, box, cache_dir, source)


def fetch_with_budget(gfs_cycle, windows, box, cache_dir, source='aws', budget_s=900):
    """Run the download in a separate process and stop it after budget_s seconds, so a slow server can never
    hold up the GFS forecast. -> (ECMWF run, offset hours, cached data) or None. Uses whatever was downloaded."""
    import multiprocessing as mp
    os.makedirs(cache_dir, exist_ok=True)
    meta = os.path.join(cache_dir, 'meta.json')
    if os.path.exists(meta):
        os.remove(meta)
    p = mp.get_context('fork').Process(target=_prefetch, args=(gfs_cycle.isoformat(), windows, box, cache_dir, source, meta))
    p.start()
    p.join(budget_s)
    if p.is_alive():
        p.terminate(); p.join(10)
        print(f'  ECMWF: stopped after {budget_s // 60} min (slow server); using what was downloaded', flush=True)
    elif p.exitcode != 0:
        print(f'  ECMWF: download failed (exit code {p.exitcode}); using what was downloaded', flush=True)
    if not os.path.exists(meta):
        return None
    m = json.load(open(meta))
    cyc = datetime.fromisoformat(m['cycle'])
    got = download(cyc, m['steps'], box, cache_dir, source, offline=True)
    return (cyc, m['off'], got) if got else None
