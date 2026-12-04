"""Picoballoon launch planner: which launch slot in the coming week gives the best chance of a lap around the globe?

For each launch slot (config: pico.launch_hours_local over pico.days_ahead days):
  - launch weather over the site from GFS: surface wind, gusts, rain, storms, and icing cloud on the climb
    (a humid layer between 0 and -20 C, where a slow foil balloon would pick up ice);
  - the GFS track at 300/250/200 hPa to the end of the run (16 days);
  - 31 GEFS ensemble tracks at 250 hPa from the newest 00Z run, which reaches 35 days: the share of members that
    complete a lap within pico.lap_days_goal, and how many stray into the storm belt or the polar region.

Data come from NOAA's open buckets on AWS: only the needed GRIB messages are fetched (HTTP byte ranges, .idx files).
Writes site/pico.json for the PICOBALLOON tab; a failure never affects the other forecasts.
"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
import yaml

from . import pico, model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GFS_S3 = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
GEFS_S3 = 'https://noaa-gefs-pds.s3.amazonaws.com'
NORTH = 15.0
SES = requests.Session()
SES.mount('https://', requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=48, max_retries=3))
ICE_LEVELS = [850, 700, 600, 500, 400, 300]


# ------------------------------------------------------------------ fetching
def _get(url, headers=None, tries=4):
    for k in range(tries):
        try:
            r = SES.get(url, headers=headers, timeout=60)
            if r.status_code in (200, 206):
                return r
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return None


def _exists(url):
    try:
        return SES.head(url, timeout=30).status_code == 200
    except requests.RequestException:
        return False


def read_idx(url):
    """-> [(var, level, start, end_or_None)] in file order."""
    r = _get(url + '.idx')
    if r is None:
        return None
    rows = [l.split(':') for l in r.text.strip().splitlines()]
    out = []
    for k, p in enumerate(rows):
        end = int(rows[k + 1][1]) - 1 if k + 1 < len(rows) else None
        out.append((p[3], p[4], int(p[1]), end, p[5] if len(p) > 5 else ''))
    return out


def fetch_fields(url, want):
    """want: [(var, level)] (first match each). -> {(var, level): (lats, lons, values)} decoded with pygrib."""
    import pygrib
    idx = read_idx(url)
    if idx is None:
        return None
    rng = []
    for v, L in want:
        m = next((x for x in idx if x[0] == v and x[1] == L), None)
        if m:
            rng.append(((v, L), m[2], m[3]))
    out = {}
    rng.sort(key=lambda x: x[1])
    groups = []                                                   # merge neighbouring messages into one request
    for key, a, b in rng:
        if groups and b is not None and groups[-1][2] is not None and a == groups[-1][2] + 1:
            groups[-1] = (groups[-1][0] + [(key, a, b)], groups[-1][1], b)
        else:
            groups.append(([(key, a, b)], a, b))
    for items, a, b in groups:
        r = _get(url, headers={'Range': f'bytes={a}-{"" if b is None else b}'})
        if r is None:
            continue
        for key, s, e in items:
            chunk = r.content[s - a:(None if e is None else e - a + 1)]
            g = pygrib.fromstring(chunk)
            la, lo = g.latlons()
            out[key] = (la[:, 0], lo[0, :], np.asarray(g.values, 'f4'))
    return out


def gfs_cycle(now=None):
    """Newest GFS run with its 1-degree f384 file on AWS."""
    now = now or datetime.now(timezone.utc)
    t = now.replace(minute=0, second=0, microsecond=0, hour=now.hour // 6 * 6)
    for _ in range(8):
        if _exists(f'{GFS_S3}/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.1p00.f384.idx'):
            return t
        t -= timedelta(hours=6)
    raise RuntimeError('no complete GFS run on AWS in the last 48 h')


def gefs_url(c, mem, fh):
    m = 'gec00' if mem == 0 else f'gep{mem:02d}'
    return f'{GEFS_S3}/gefs.{c:%Y%m%d}/{c:%H}/atmos/pgrb2ap5/{m}.t{c:%H}z.pgrb2a.0p50.f{fh:03d}'


def gefs_cycle(until_h, now=None):
    """Newest GEFS run that reaches until_h (hours since the epoch) with all members: a 00Z run (840 h) if
    possible, else the newest complete 16-day run. -> (run, last forecast hour to fetch) or (None, None)."""
    now = now or datetime.now(timezone.utc)
    t0 = now.replace(minute=0, second=0, microsecond=0, hour=now.hour // 6 * 6)
    for k in range(12):
        t = t0 - timedelta(hours=6 * k)
        need = int(np.ceil((until_h - _h(t)) / 6) * 6)
        if t.hour == 0 and need <= 840 and _exists(gefs_url(t, 30, need) + '.idx'):
            return t, need
    for k in range(8):
        t = t0 - timedelta(hours=6 * k)
        if _exists(gefs_url(t, 30, 384) + '.idx'):
            return t, 384
    return None, None


class Series(pico.Grid):
    """In-memory winds: hours since the epoch, U/V (T, L, ny, nx) on a lat-ascending, 0..360 grid."""
    def __init__(self, lats, lons, hours, U, V):
        super().__init__(lats, lons)
        self.hours, self.U, self.V = np.asarray(hours, 'f8'), U, V

    def uv(self, t, lev, lat, lon):
        k = int(np.clip(np.searchsorted(self.hours, t, side='right') - 1, 0, len(self.hours) - 2))
        w = float(np.clip((t - self.hours[k]) / (self.hours[k + 1] - self.hours[k]), 0, 1))
        u = (1 - w) * self.interp(self.U[k], lev, lat, lon) + w * self.interp(self.U[k + 1], lev, lat, lon)
        v = (1 - w) * self.interp(self.V[k], lev, lat, lon) + w * self.interp(self.V[k + 1], lev, lat, lon)
        return u, v


def _h(t):
    return (t - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds() / 3600


def _cut(lats, lons, vals, stride=1):
    """Southern hemisphere + margin, every stride-th point; returns lat-ascending, 0..360 arrays."""
    g = pico.Grid(lats, lons)
    a = g.prep(vals.reshape(len(lats), len(lons)))
    keep = g.lats <= NORTH + 1e-6
    return g.lats[keep][::stride].copy(), g.lons[::stride].copy(), np.ascontiguousarray(a[keep][::stride, ::stride])


def load_gfs(cyc, levels, weather_h, workers=16):
    """GFS 1-degree: winds at the float levels every 6 h to 384 h, plus launch-weather fields up to weather_h."""
    wind = [(v, f'{L} mb') for L in levels for v in ('UGRD', 'VGRD')]
    wx = [(v, f'{L} mb') for L in ICE_LEVELS for v in ('TMP', 'RH')] + [
        ('UGRD', '10 m above ground'), ('VGRD', '10 m above ground'), ('GUST', 'surface'), ('PRATE', 'surface'),
        ('CAPE', 'surface')]
    steps = list(range(0, 385, 6))

    def one(fh):
        url = f'{GFS_S3}/gfs.{cyc:%Y%m%d}/{cyc:%H}/atmos/gfs.t{cyc:%H}z.pgrb2.1p00.f{fh:03d}'
        return fh, fetch_fields(url, wind + (wx if fh <= weather_h else []))
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, steps))
    ok = [fh for fh in steps if res[fh] and all(k in res[fh] for k in wind)]
    print(f'  GFS {cyc:%Y-%m-%d %HZ}: {len(ok)}/{len(steps)} steps in {time.time() - t0:.0f} s', flush=True)
    lats, lons, _ = _cut(*res[ok[0]][wind[0]])
    U = np.stack([np.stack([_cut(*res[fh][('UGRD', f'{L} mb')])[2] for L in levels]) for fh in ok])
    V = np.stack([np.stack([_cut(*res[fh][('VGRD', f'{L} mb')])[2] for L in levels]) for fh in ok])
    W = Series(lats, lons, [_h(cyc) + fh for fh in ok], U, V)
    weather = {fh: res[fh] for fh in ok if fh <= weather_h}
    return W, weather


def load_gefs(cyc, level, last_h, workers=48):
    """GEFS 0.5-degree, 31 members, u/v at one level every 6 h, thinned to 1 degree. Members are the 'levels'."""
    steps = list(range(0, last_h + 1, 6))
    want = [('UGRD', f'{level} mb'), ('VGRD', f'{level} mb')]
    t0 = time.time()
    f0 = fetch_fields(gefs_url(cyc, 0, 0), want)
    if not f0 or len(f0) < 2:
        return None
    la, lo, _ = _cut(*f0[want[0]], stride=2)
    U = np.full((len(steps), 31, len(la), len(lo)), np.nan, 'f4'); V = np.full_like(U, np.nan)

    def one(j):
        m, k = j
        f = fetch_fields(gefs_url(cyc, m, steps[k]), want)
        if f and len(f) == 2:
            U[k, m] = _cut(*f[want[0]], stride=2)[2]
            V[k, m] = _cut(*f[want[1]], stride=2)[2]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [(m, k) for m in range(31) for k in range(len(steps))]))
    ok = ~np.isnan(U[:, :, 0, 0]).any(axis=1) & ~np.isnan(V[:, :, 0, 0]).any(axis=1)
    n = int(np.argmin(ok)) if not ok.all() else len(steps)      # complete steps from the start
    print(f'  GEFS {cyc:%Y-%m-%d %HZ}: {n}/{len(steps)} steps x 31 members in {time.time() - t0:.0f} s', flush=True)
    if n < 2:
        return None
    return Series(la, lo, [_h(cyc) + fh for fh in steps[:n]], U[:n], V[:n])


# ------------------------------------------------------------------ launch weather
def _at(f, lat, lon):
    lats, lons, vals = f
    g = pico.Grid(lats, lons)
    return float(g.interp(g.prep(vals.reshape(len(lats), len(lons)))[None], np.array([0]), np.array([lat]), np.array([lon]))[0])


def launch_weather(weather, cyc, t_slot, s, pc):
    """Checks at the launch site for the GFS step nearest the slot. -> (status, checks, values)."""
    fh = min(weather, key=lambda h: abs(_h(cyc) + h - _h(t_slot)), default=None)
    if fh is None or abs(_h(cyc) + fh - _h(t_slot)) > 3.1:
        return 'marginal', [dict(level='marginal', text='no launch-weather data for this slot')], {}
    f = weather[fh]
    val = lambda k: _at(f[k], s['lat'], s['lon']) if k in f else None
    u, v = val(('UGRD', '10 m above ground')), val(('VGRD', '10 m above ground'))
    wind = None if u is None else 3.6 * float(np.hypot(u, v))
    gust = None if val(('GUST', 'surface')) is None else 3.6 * val(('GUST', 'surface'))
    rain = None if val(('PRATE', 'surface')) is None else 3600 * val(('PRATE', 'surface'))
    cape = val(('CAPE', 'surface'))
    ice = []
    for L in ICE_LEVELS:
        T, RH = val(('TMP', f'{L} mb')), val(('RH', f'{L} mb'))
        if T is not None and RH is not None:
            ice.append((L, T - 273.15, RH))
    checks = []
    add = lambda lvl, txt: checks.append(dict(level=lvl, text=txt))
    if wind is not None:
        add('nogo' if wind > pc['max_wind_kmh'] else 'marginal' if wind > 0.7 * pc['max_wind_kmh'] else 'go',
            f'surface wind {wind:.0f} km/h (limit {pc["max_wind_kmh"]})')
    if gust is not None:
        add('nogo' if gust > pc['max_gust_kmh'] else 'go', f'gusts {gust:.0f} km/h (limit {pc["max_gust_kmh"]})')
    if rain is not None:
        add('nogo' if rain > pc['max_rain_mmh'] else 'go', f'rain {rain:.1f} mm/h' if rain >= 0.05 else 'no rain')
    if cape is not None:
        add('nogo' if cape > pc['max_cape'] else 'go', f'storm energy (CAPE) {cape:.0f} J/kg (limit {pc["max_cape"]})')
    icy = [(L, T, RH) for L, T, RH in ice if -20 <= T <= 0]
    worst_rh = max((RH for _, _, RH in icy), default=None)
    if worst_rh is None:
        add('go', 'no layer between 0 and -20 °C on the climb')
    else:
        L, T, RH = max(icy, key=lambda x: x[2])
        lvl = 'nogo' if RH >= pc['icing_rh'] else 'marginal' if RH >= pc['icing_rh_marginal'] else 'go'
        add(lvl, f'icing risk on the climb: humidity {RH:.0f}% at {L} hPa ({T:.0f} °C)' if lvl != 'go'
            else f'dry through the icing layer (max {RH:.0f}% between 0 and -20 °C)')
    vals = dict(wind_kmh=None if wind is None else round(wind), gust_kmh=None if gust is None else round(gust),
                rain_mmh=None if rain is None else round(rain, 1), cape=None if cape is None else round(cape),
                ice=[[L, round(T, 1), round(RH)] for L, T, RH in ice])
    return model.worst(checks), checks, vals


# ------------------------------------------------------------------ flying
def fly_many(W, starts_h, levs, lat0, lon0, ends_h, dt_h=1.0, rec_h=6):
    """All tracks on one clock. -> (n, nrec, 2) lat, unwrapped lon (NaN after each track's end)."""
    n = len(starts_h)
    starts_h, ends_h, levs = np.asarray(starts_h, 'f8'), np.asarray(ends_h, 'f8'), np.asarray(levs)
    nrec = int(np.max(ends_h - starts_h) / rec_h) + 1
    tr = np.full((n, nrec, 2), np.nan, 'f4')
    lat = np.full(n, lat0, 'f8'); lon = np.full(n, lon0 % 360, 'f8')
    t = starts_h.min()
    while t <= ends_h.max() + 1e-6:
        age = t - starts_h
        on = (age >= -1e-6) & (t <= ends_h + 1e-6)
        rec = on & (np.abs(np.mod(age + 1e-6, rec_h)) < 1e-3)
        if rec.any():
            k = np.rint(age[rec] / rec_h).astype(int)
            tr[np.nonzero(rec)[0], k] = np.c_[lat[rec], lon[rec]]
        run = on & (t + dt_h <= ends_h + 1e-6)
        if run.any():
            lat[run], lon[run] = pico.step(W.uv, t, lat[run], lon[run], levs[run], dt_h * 3600)
        t += dt_h
    return tr


def _valid(tr):
    return tr[~np.isnan(tr[:, 0])]


def plan(cfg):
    pc = cfg['pico']
    s = next(x for x in model.sites(cfg) if x['key'] == pc.get('site', cfg['site'].get('key', 'northam')))
    tz = timedelta(hours=s.get('timezone_hours', 8))
    levels, main = pc['levels_hpa'], pc['main_hpa']
    now = datetime.now(timezone.utc)
    cyc = gfs_cycle(now)
    first = (now + tz).replace(hour=0, minute=0, second=0, microsecond=0)
    slots = [first + timedelta(days=d, hours=hl) - tz for d in range(pc['days_ahead'] + 1)
             for hl in pc['launch_hours_local']]
    slots = [t for t in slots if t > now + timedelta(hours=1)][:pc['days_ahead'] * len(pc['launch_hours_local'])]
    W, weather = load_gfs(cyc, levels, weather_h=int((_h(slots[-1]) - _h(cyc))) + 6)
    horizon = pc['ens_days']
    ec, last = gefs_cycle(_h(slots[-1]) + horizon * 24, now)
    E = load_gefs(ec, main, last) if ec else None

    # GFS: every slot at every level, to the end of the run
    st, lv = [], []
    for t in slots:
        for li in range(len(levels)):
            st.append(_h(t)); lv.append(li)
    T_end = W.hours[-1]
    det = fly_many(W, st, lv, s['lat'], s['lon'], [T_end] * len(st))
    # GEFS: every slot x 31 members, for up to `horizon` days
    ens = None
    if E is not None:
        st2, lv2, en2 = [], [], []
        for t in slots:
            for m in range(31):
                st2.append(_h(t)); lv2.append(m); en2.append(min(_h(t) + horizon * 24, E.hours[-1]))
        ens = fly_many(E, st2, lv2, s['lat'], s['lon'], en2)

    out_slots = []
    goal = pc['lap_days_goal']
    for k, t in enumerate(slots):
        loc = t + tz
        wstat, checks, wv = launch_weather(weather, cyc, t, s, pc)
        d = {}
        for li, L in enumerate(levels):
            tr = _valid(det[k * len(levels) + li])
            m = pico.lap_metrics(tr, 6, pc['tropics_lat'], pc['polar_lat'])
            m['days'] = round((len(tr) - 1) * 6 / 24, 1)
            m['path'] = [[round(float(a), 2), round(float(b), 2)] for a, b in tr]
            d[str(L)] = m
        e = None
        if ens is not None:
            ms, paths = [], []
            for m in range(31):
                tr = _valid(ens[k * 31 + m])
                mm = pico.lap_metrics(tr, 6, pc['tropics_lat'], pc['polar_lat'])
                mm['days'] = (len(tr) - 1) * 6 / 24
                ms.append(mm)
                paths.append([[round(float(a), 1), round(float(b), 1)] for a, b in tr[::2]])
            hz = min(x['days'] for x in ms)
            laps = np.array([x['lap_days'] if x['lap_days'] is not None else np.inf for x in ms])
            srt = np.sort(laps)
            q = lambda p: (lambda v: None if not np.isfinite(v) else round(float(v), 1))(srt[int(round(p / 100 * (len(srt) - 1)))])
            e = dict(n=31, horizon_d=round(hz, 1), p_goal=round(float(np.mean(laps <= goal)), 3),
                     p_lap=round(float(np.mean(np.isfinite(laps))), 3), median=q(50), p25=q(25), p75=q(75),
                     p_tropics=round(float(np.mean([x['tropics'] > 0 for x in ms])), 3),
                     p_polar=round(float(np.mean([x['polar'] > 0 for x in ms])), 3),
                     progress16=round(float(np.median([_progress(_valid(ens[k * 31 + m]), 16) for m in range(31)])), 3),
                     paths=paths)
        rating = _rate(e, d[str(main)], pc)
        status = 'nogo' if wstat == 'nogo' else ('fair' if wstat == 'marginal' and rating == 'good' else rating)
        out_slots.append(dict(utc=t.strftime('%Y-%m-%dT%H:%MZ'), date=loc.strftime('%Y-%m-%d'),
                              local=loc.strftime('%H:%M'), lead_days=round((_h(t) - _h(now)) / 24, 1),
                              weather=wstat, checks=checks, wx=wv, rating=rating, status=status, det=d, ens=e))
    best = max((x for x in out_slots if x['status'] != 'nogo'), key=_score, default=None)
    return dict(generated=now.strftime('%Y-%m-%dT%H:%MZ'), gfs_cycle=cyc.strftime('%Y-%m-%dT%HZ'),
                gefs_cycle=ec.strftime('%Y-%m-%dT%HZ') if ec and E is not None else None,
                site=dict(name=s['name'], lat=s['lat'], lon=s['lon']), levels=levels, main=main,
                level_km={'300': 9.2, '250': 10.4, '200': 11.8}, goal_days=goal, ens_days=horizon,
                tropics_lat=pc['tropics_lat'], polar_lat=pc['polar_lat'],
                best=best['utc'] if best else None, slots=out_slots)


def _progress(tr, days):
    """Share of a lap done after `days` (or at the end of the track if shorter)."""
    k = min(len(tr) - 1, int(days * 4))
    return min(abs(float(tr[k, 1] - tr[0, 1])) / 360, 1.0) if k > 0 else 0.0


def _rate(e, d, pc):
    if e is None:
        p, pt, pp = (1.0 if d['lap_days'] and d['lap_days'] <= pc['lap_days_goal'] else 0.0), float(d['tropics'] > 0), float(d['polar'] > 0)
    else:
        p, pt, pp = e['p_goal'], e['p_tropics'], e['p_polar']
    risk = max(pt, pp)
    if p >= pc['good_p'] and risk <= pc['max_risk']:
        return 'good'
    if p >= pc['fair_p'] or (e and e['progress16'] >= 0.75):
        return 'fair'
    return 'poor'


def _score(x):
    e = x['ens']
    base = (e['p_goal'] + 0.5 * e['progress16']) * (1 - 0.5 * max(e['p_tropics'], e['p_polar'])) if e else \
        (x['det']['250']['lap_frac'] if '250' in x['det'] else 0)
    return base - (0.3 if x['weather'] == 'marginal' else 0)


def main():
    """Writes site/pico.json. On any failure the last good result (kept in .cache/pico) is used, marked stale."""
    import shutil, traceback
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
    if not (cfg.get('pico') or {}).get('enabled'):
        print('picoballoon planner disabled in config.yaml'); return
    os.makedirs(os.path.join(ROOT, 'site'), exist_ok=True)
    p = os.path.join(ROOT, 'site', 'pico.json')
    keep = os.path.join(ROOT, '.cache', 'pico', 'pico.json')
    t0 = time.time()
    try:
        out = plan(cfg)
    except Exception:
        traceback.print_exc()
        if os.path.exists(keep):
            d = json.load(open(keep)); d['stale'] = True
            json.dump(d, open(p, 'w'), separators=(',', ':'))
            print('picoballoon planner failed: kept the previous result')
        return
    with open(p, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    os.makedirs(os.path.dirname(keep), exist_ok=True)
    shutil.copy(p, keep)
    print(f'{p} written ({os.path.getsize(p) / 1e3:.0f} kB) in {time.time() - t0:.0f} s')
    for x in out['slots']:
        e = x['ens'] or {}
        print(f"  {x['date']} {x['local']}: {x['status']:8s} weather {x['weather']:8s} "
              f"lap<= {out['goal_days']} d {e.get('p_goal', '-')}, median {e.get('median')}, "
              f"tropics {e.get('p_tropics')}, polar {e.get('p_polar')}, GFS 250 lap {x['det']['250']['lap_days']}")


if __name__ == '__main__':
    main()
