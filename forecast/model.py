"""Trajectory, launch-condition checks and floating-band metrics."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI

G0, KM_DEG = 9.80665, 111.32
# rough WA coastline (lat, lon); west of it (or south of the last point) = ocean
COAST = np.array([(-28.5, 114.6), (-29.0, 114.9), (-29.5, 114.97), (-30.0, 115.0), (-30.5, 115.06),
                  (-31.0, 115.33), (-31.5, 115.62), (-32.0, 115.75), (-32.5, 115.73), (-33.0, 115.67),
                  (-33.3, 115.64), (-33.55, 115.35), (-34.0, 115.05), (-34.4, 115.15)])


try:                                   # 1 km global land mask (pip install global-land-mask)
    from global_land_mask import globe as _globe
except ImportError:
    _globe = None


def over_ocean(lat, lon):
    if _globe is not None:
        return not bool(_globe.is_land(float(lat), float(lon)))
    if lat < COAST[-1, 0]:
        return True
    return bool(lon < np.interp(lat, COAST[::-1, 0], COAST[::-1, 1]))


def dist_km(lat0, lon0, lat, lon):
    dy = (lat - lat0) * KM_DEG
    dx = (lon - lon0) * KM_DEG * np.cos(np.radians(lat0))
    return float(np.hypot(dx, dy)), float(np.degrees(np.arctan2(dx, dy)) % 360)


def in_polygon(lat, lon, poly):
    """Ray casting; poly = [[lat, lon], ...]"""
    inside, n = False, len(poly)
    for i in range(n):
        (y1, x1), (y2, x2) = poly[i], poly[(i + 1) % n]
        if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def zone_hit(avoid, lat, lon):
    """Name of the first no-landing zone containing the point, else None."""
    for z in avoid or []:
        if 'polygon' in z:
            if in_polygon(lat, lon, z['polygon']):
                return z['name']
        elif dist_km(z['lat'], z['lon'], lat, lon)[0] < z['radius_km']:
            return z['name']
    return None


def sites(cfg):
    """All launch sites: the main `site` plus `other_sites`, each with the shared launch settings."""
    base = cfg['site']
    shared = {k: base[k] for k in ('timezone_hours', 'launch_minutes_before_sunrise')}
    out = [dict(shared, key=base.get('key', 'northam'), **{k: v for k, v in base.items() if k not in shared and k != 'key'})]
    for o in cfg.get('other_sites') or []:
        out.append(dict(shared, **o))
    return out


def compass(brg):
    return ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'][int((brg + 11.25) // 22.5) % 16]


class Winds:
    """u, v, geopotential height columns, interpolated in time and space. times in hours (any origin)."""

    def __init__(self, times_h, lats, lons, U, V, GH):
        # U, V, GH: (T, L, ny, nx) -> (T, ny, nx, L, 3)
        arr = np.moveaxis(np.stack([U, V, GH], -1), 1, 3)
        self.t = np.asarray(times_h, float)
        self.f = RGI((self.t, lats, lons), arr, bounds_error=False, fill_value=None)

    def column(self, t, lat, lon):
        c = self.f([[t, lat, lon]])[0]
        o = np.argsort(c[:, 2])
        return c[o, 2], c[o, 0], c[o, 1]          # height m (ascending), u, v

    def at(self, t, lat, lon, h):
        H, u, v = self.column(t, lat, lon)
        return np.interp(h, H, u), np.interp(h, H, v)


class Blend:
    """Winds from `low` (e.g. ECMWF) up to h0, from `high` (GFS) above h1, mixed linearly in between."""

    def __init__(self, low, high, h0=18000.0, h1=20000.0):
        self.low, self.high, self.h0, self.h1 = low, high, h0, h1

    def at(self, t, lat, lon, h):
        if h <= self.h0:
            return self.low.at(t, lat, lon, h)
        if h >= self.h1:
            return self.high.at(t, lat, lon, h)
        w = (h - self.h0) / (self.h1 - self.h0)
        a, b = self.low.at(t, lat, lon, h), self.high.at(t, lat, lon, h)
        return (1 - w) * a[0] + w * b[0], (1 - w) * a[1] + w * b[1]


def second_model_check(r, e, c, avoid, agree_km, name='ECMWF'):
    """Compare the second model's landing with the main one. Returns a check dict or None.
    marginal if the second model's landing breaks a landing rule, or the two landings are far apart."""
    if e is None:
        return None
    if e['over_ocean']:
        return dict(check='model', level='marginal', text=f'{name} lands over the ocean')
    zn = zone_hit(avoid, e['landing_lat'], e['landing_lon'])
    if zn:
        return dict(check='model', level='marginal', text=f'{name} lands in {zn}')
    if e['landing_km'] > c['max_landing_km']:
        return dict(check='model', level='marginal', text=f'{name} lands {e["landing_km"]:.0f} km away')
    if e['diff_km'] > agree_km:
        return dict(check='model', level='marginal', text=f'models differ by {e["diff_km"]:.0f} km')
    return dict(check='model', level='go', text=f'{name} agrees (within {e["diff_km"]:.0f} km)')


def rho(h):
    """Air density, US Standard Atmosphere 1976 (0-51 km), kg/m3."""
    h = min(max(float(h), -500.0), 51000.0)
    if h < 11000:
        T = 288.15 - 0.0065 * h; P = 101325.0 * (T / 288.15) ** 5.25588
    elif h < 20000:
        T = 216.65; P = 22632.06 * np.exp(-0.000157689 * (h - 11000))
    elif h < 32000:
        T = 216.65 + 0.001 * (h - 20000); P = 5474.889 * (216.65 / T) ** 34.1632
    elif h < 47000:
        T = 228.65 + 0.0028 * (h - 32000); P = 868.0187 * (228.65 / T) ** 12.2011
    else:
        T = 270.65; P = 110.9063 * np.exp(-0.000126225 * (h - 47000))
    return P / (287.053 * T)


class Terrain:
    """Ground height (m) from the model orography; outside the grid, the fallback height."""

    def __init__(self, lats, lons, hgt, fallback):
        self.f = RGI((lats, lons), hgt, bounds_error=False, fill_value=np.nan)
        self.fallback = fallback

    def __call__(self, lat, lon):
        v = float(self.f([[lat, lon]])[0])
        return v if np.isfinite(v) else self.fallback


def _ground(g, lat, lon):
    return g(lat, lon) if callable(g) else g


def fly(W, t0, lat0, lon0, ground_m, fl, dt=20.0, terrain=None):
    """Ascent -> burst -> descent to the terrain height under the balloon.
    Returns landing (lat, lon), burst (lat, lon), duration min,
    path [[lat, lon, altitude m, minutes since launch], ...] every 5 min (used by the COVERAGE tab)"""
    lat, lon, h, t = lat0, lon0, ground_m, t0
    terrain = terrain if terrain is not None else ground_m
    path, burst, k = [[lat, lon, round(h), 0.0]], None, 0
    while True:
        u, v = W.at(t, lat, lon, h)
        lat += v * dt / 1000 / KM_DEG
        lon += u * dt / 1000 / (KM_DEG * np.cos(np.radians(lat)))
        t += dt / 3600
        k += 1
        if burst is None:
            h += fl['ascent_ms'] * dt
            if h >= fl['burst_km'] * 1000:
                burst = (lat, lon)
        else:
            h -= fl['descent_sea_level_ms'] * np.sqrt(1.225 / rho(h)) * dt
        if k % 15 == 0 or (burst is not None and len(path) and path[-1][2] < h):    # keep the burst point too
            path.append([round(lat, 4), round(lon, 4), round(h), round((t - t0) * 60, 1)])
        if burst is not None and h <= _ground(terrain, lat, lon):
            path.append([round(lat, 4), round(lon, 4), round(max(h, 0)), round((t - t0) * 60, 1)])
            return (lat, lon), burst, (t - t0) * 60, path


def profile_metrics(H, u, v, band_km, min_layer):
    z = np.arange(0.5, 35.01, 0.25) * 1000
    uu, vv = np.interp(z, H, u), np.interp(z, H, v)
    sp = np.hypot(uu, vv)
    zk = z / 1000
    band = (zk >= band_km[0]) & (zk <= band_km[1])
    trop = (zk >= 5) & (zk <= 16)
    strat = (zk >= 15) & (zk <= 30)
    zs, us = zk[strat], uu[strat]
    cross = np.where(np.diff(np.sign(us)) != 0)[0]
    zero = float(zs[cross[0]] + 0.25 * us[cross[0]] / (us[cross[0]] - us[cross[0] + 1])) if len(cross) else None
    hd = np.sort(np.degrees(np.arctan2(uu[band], vv[band]))[sp[band] > min_layer] % 360)
    arc = 0.0 if len(hd) < 2 else float(360 - np.diff(np.r_[hd, hd[0] + 360]).max())
    return dict(jet_kmh=float(sp[trop].max() * 3.6), jet_alt_km=float(zk[trop][sp[trop].argmax()]),
                zero_wind_km=zero, band_min_ms=float(sp[band].min()),
                band_min_alt_km=float(zk[band][sp[band].argmin()]), steering_arc_deg=arc,
                profile=dict(z_km=zk[::4].round(2).tolist(), u_kmh=(uu[::4] * 3.6).round(1).tolist(),
                             v_kmh=(vv[::4] * 3.6).round(1).tolist()))


def fog_risk(vis_m, t2_k, td2_k, wind10_ms, low_cloud_pct):
    """Heuristic fog risk at dawn: model visibility, or saturated + calm air near the ground."""
    dd = None if t2_k is None or td2_k is None else t2_k - td2_k
    if vis_m is not None and vis_m < 1000:
        return 'high'
    if dd is not None and dd <= 1.0 and wind10_ms is not None and wind10_ms < 2.5:
        return 'high'
    if vis_m is not None and vis_m < 5000:
        return 'moderate'
    if dd is not None and dd <= 2.5 and wind10_ms is not None and wind10_ms < 4:
        return 'moderate'
    return 'low'


def weather_checks(r, c):
    """Launch weather: surface wind, gusts, fog, rain, storms. Same limits for both modes (burst_mode section)."""
    checks = []

    def add(name, level, text):
        checks.append(dict(check=name, level=level, text=text))

    w = r['wind10_kmh']
    if w is None:
        add('wind', 'marginal', 'no surface wind data')
    else:
        add('wind', 'go' if w < c['max_launch_wind_kmh'] else 'marginal' if w < c['marginal_launch_wind_kmh'] else 'nogo',
            f'launch wind {w:.0f} km/h')
    g = r.get('gust_kmh')
    if g is not None and g > c['max_gust_kmh']:
        add('gust', 'marginal', f'gusts {g:.0f} km/h')
    f = r['fog']
    allowed = ['low'] if c['fog_allowed'] == 'low' else ['low', 'moderate']
    add('fog', 'go' if f in allowed else 'marginal' if f == 'moderate' else 'nogo', f'fog risk {f}')
    rain = r['rain_mmh']
    if rain is not None:
        add('rain', 'go' if rain < c['max_rain_mmh'] else 'marginal' if rain < c['marginal_rain_mmh'] else 'nogo',
            'no rain' if rain < c['max_rain_mmh'] else f'rain {rain:.1f} mm/h')
    cape = r['cape']
    if cape is not None:
        add('storm', 'go' if cape < c['max_cape'] else 'marginal' if cape < c['marginal_cape'] else 'nogo',
            'no storm risk' if cape < c['max_cape'] else f'storm risk (CAPE {cape:.0f})')
    return checks


def worst(checks):
    lv = [x['level'] for x in checks]
    return 'nogo' if 'nogo' in lv else 'marginal' if 'marginal' in lv else 'go'


def burst_status(r, c, avoid):
    """r: day result dict; c: burst_mode config. Returns status, list of (check, level, text)."""
    checks = []

    def add(name, level, text):
        checks.append(dict(check=name, level=level, text=text))

    L = r['landing_km']
    if r['landing_over_ocean']:
        add('landing', 'nogo', 'lands over the ocean')
    elif L > c['marginal_landing_km']:
        add('landing', 'nogo', f'lands {L:.0f} km away')
    elif L > c['max_landing_km']:
        add('landing', 'marginal', f'lands {L:.0f} km away')
    else:
        add('landing', 'go', f'{L:.0f} km {compass(r["landing_bearing"])}')
    zn = zone_hit(avoid, r['landing_lat'], r['landing_lon'])
    if zn:
        add('zone', 'nogo', f'lands in {zn}')
    checks += weather_checks(r, c)
    if r['daylight_after_landing_h'] < c['min_daylight_after_landing_h']:
        add('daylight', 'nogo', 'lands too close to sunset')
    lv = [x['level'] for x in checks]
    status = 'nogo' if 'nogo' in lv else 'marginal' if 'marginal' in lv else 'go'
    return status, checks


def float_status(m, c):
    calm = m['band_min_ms'] <= c['max_band_min_wind_ms']
    arc = m['steering_arc_deg'] >= c['min_steering_arc_deg']
    return ('good' if calm and arc else 'fair' if calm or arc else 'poor'), dict(calm_layer=calm, steering=arc)


# ------------------------------------------------------------------ floating (no station-keeping)
class Level:
    """Winds on one constant-height surface: (t, lat, lon) -> u, v. Much faster than full columns."""

    def __init__(self, W, times_h, lats, lons, U, V, GH, h):
        T, Lv, ny, nx = U.shape
        uu, vv = np.empty((T, ny, nx), 'f4'), np.empty((T, ny, nx), 'f4')
        g = np.moveaxis(GH, 1, -1); u = np.moveaxis(U, 1, -1); v = np.moveaxis(V, 1, -1)   # (T, ny, nx, L)
        o = np.argsort(g, axis=-1)
        g, u, v = [np.take_along_axis(a, o, -1) for a in (g, u, v)]
        k = np.clip((g < h).sum(-1), 1, Lv - 1)[..., None]
        g0, g1 = np.take_along_axis(g, k - 1, -1)[..., 0], np.take_along_axis(g, k, -1)[..., 0]
        f = np.clip((h - g0) / (g1 - g0), 0, 1)
        for out, a in ((uu, u), (vv, v)):
            a0, a1 = np.take_along_axis(a, k - 1, -1)[..., 0], np.take_along_axis(a, k, -1)[..., 0]
            out[:] = a0 + f * (a1 - a0)
        self.f = RGI((np.asarray(times_h, float), lats, lons), np.stack([uu, vv], -1), bounds_error=False, fill_value=None)
        self.t1, self.box = float(times_h[-1]), (lats[0], lats[-1], lons[0], lons[-1])

    def at(self, t, lat, lon):
        return self.f([[t, lat, lon]])[0]

    def inside(self, lat, lon, margin=0.3):
        a, b, c, d = self.box
        return a + margin <= lat <= b - margin and c + margin <= lon <= d - margin


def descend(W, t, lat, lon, h, ground_m, des_ms, dt=60.0):
    """ground_m: a height or a Terrain"""
    """Cut-down from altitude h: parachute descent. -> landing lat, lon, minutes"""
    t0 = t
    while h > _ground(ground_m, lat, lon):
        u, v = W.at(t, lat, lon, h)
        lat += v * dt / 1000 / KM_DEG
        lon += u * dt / 1000 / (KM_DEG * np.cos(np.radians(lat)))
        h -= des_ms * np.sqrt(1.225 / rho(h)) * dt
        t += dt / 3600
    return lat, lon, (t - t0) * 60


def cut_safe(lat0, lon0, llat, llon, fc, avoid):
    L, _ = dist_km(lat0, lon0, llat, llon)
    if over_ocean(llat, llon):
        return False, L, 'ocean'
    if L > fc['max_range_km']:
        return False, L, 'range'
    if zone_hit(avoid, llat, llon):
        return False, L, 'zone'
    return True, L, ''


def float_flight(W, LV, t0, site, fl, fc, avoid, check_h=1.0, dt_drift=120.0, terrain=None):
    """Launch at t0 (hours), climb at the ascent rate to LV's height, then drift with the wind until the
    forecast ends or the balloon leaves the forecast area. Every check_h hours: where would the payload
    land if we cut now? Returns dict with hourly path and the cut-down timeline."""
    h_float = fc['_h']
    lat, lon, h, t = site['lat'], site['lon'], site['ground_m'], t0
    path = [[round(lat, 3), round(lon, 3)]]
    while h < h_float:                                   # ascent (full columns)
        u, v = W.at(t, lat, lon, h)
        lat += v * 20 / 1000 / KM_DEG
        lon += u * 20 / 1000 / (KM_DEG * np.cos(np.radians(lat)))
        h += fl['ascent_ms'] * 20
        t += 20 / 3600
    t_float = t
    path.append([round(lat, 3), round(lon, 3)])
    cuts, next_cut, end = [], t, 'end of forecast'
    reach = fc['max_range_km'] + 250                     # beyond this a cut can't land in range: stop checking
    while True:
        if t >= next_cut:
            if t + 1.0 >= W.t[-1]:                         # not enough forecast left to fly a cut-down
                break
            d, _ = dist_km(site['lat'], site['lon'], lat, lon)
            if d < reach:
                llat, llon, _ = descend(W, t, lat, lon, h_float, terrain or site['ground_m'], fl['descent_sea_level_ms'])
                ok, L, why = cut_safe(site['lat'], site['lon'], llat, llon, fc, avoid)
            else:
                llat = llon = None; ok, L, why = False, None, 'range'
            cuts.append(dict(h=round(t - t0, 2), lat=round(lat, 3), lon=round(lon, 3), ok=ok, why=why,
                             land=None if llat is None else [round(llat, 3), round(llon, 3)],
                             land_km=None if L is None else round(L)))
            path.append([round(lat, 3), round(lon, 3)])
            next_cut += check_h
        if t + dt_drift / 3600 > LV.t1:
            break
        if not LV.inside(lat, lon):
            end = 'leaves forecast area'
            break
        u, v = LV.at(t, lat, lon)
        lat += v * dt_drift / 1000 / KM_DEG
        lon += u * dt_drift / 1000 / (KM_DEG * np.cos(np.radians(lat)))
        t += dt_drift / 3600
    # first continuous safe window
    safe_h, last, why = 0.0, None, end
    for c in cuts:
        if c['ok']:
            last = c
        else:
            why = {'ocean': 'cut later would land in the ocean', 'range': f'cut later would land beyond {fc["max_range_km"]} km',
                   'zone': 'cut later would land in a no-landing zone'}[c['why']]
            break
    else:
        why = f'still safe at the {end}'
    if last:
        safe_h = last['h']
    exit_h = next((c['h'] for c in cuts if dist_km(site['lat'], site['lon'], c['lat'], c['lon'])[0] > fc['max_range_km']), None)
    open_end = all(c['ok'] for c in cuts) and bool(cuts)
    return dict(float_km=round(h_float / 1000, 1), open_end=open_end, ascent_h=round(t_float - t0, 2), tracked_h=round(t - t0, 1),
                safe_h=round(safe_h, 1), window_end=why, last_cut=last, exit_300_h=exit_h, end=end,
                path=path, cuts=[[c['h'], int(c['ok']), c['why'][:1]] + (c['land'] or []) for c in cuts])


def float_rating(safe_h, fc, weather='go'):
    """Float time sets GOOD/FAIR/POOR; launch weather can veto (NO-GO) or cap at FAIR (marginal)."""
    base = 'good' if safe_h >= fc['good_float_h'] else 'fair' if safe_h >= fc['fair_float_h'] else 'poor'
    if weather == 'nogo':
        return 'nogo'
    if weather == 'marginal' and base == 'good':
        return 'fair'
    return base
