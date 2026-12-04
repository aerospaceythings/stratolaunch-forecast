"""Picoballoon drift: many foil balloons floating around the globe on constant-pressure surfaces.

A superpressure foil balloon (a party balloon with a few grams of free lift) floats at roughly 9-12 km, i.e. about
300-200 hPa, right in the subtropical jet. Each balloon is moved through gridded winds (bilinear in space, linear in
time, longitudes wrap around the globe) with a midpoint (RK2) step. All balloons share one clock, so a whole set of
launches - every day of five years, or every launch slot of the coming week - is flown in one pass.

Simplifications (also listed on the website):
  - the balloon stays on one pressure level; real foil balloons sink a little at night and rise by day;
  - the climb (2-4 h) is not flown: the drift starts over the launch site;
  - the flight never fails: icing, storms and leaks are not modelled, only flagged through where the track goes.
"""
import math
import numpy as np

R = 6371.0e3
LAP = 360.0


class Grid:
    """Regular global lat/lon grid. lons may be given in any convention; they are mapped to [0, 360)."""
    def __init__(self, lats, lons):
        lats = np.asarray(lats, 'f8'); lons = np.mod(np.asarray(lons, 'f8'), 360)
        self.flip_lat = lats[0] > lats[-1]
        self.lats = lats[::-1] if self.flip_lat else lats
        order = np.argsort(lons, kind='stable')
        lons = lons[order]
        keep = np.r_[True, np.diff(lons) > 1e-6]                 # drop a duplicate 0/360 column
        self.lon_idx = order[keep]
        self.lons = lons[keep]
        self.dlon = float(np.median(np.diff(self.lons)))
        self.dlat = float(np.median(np.diff(self.lats)))
        self.nx = len(self.lons)
        if abs(self.nx * self.dlon - 360) > 1e-3:
            raise ValueError(f'grid is not global in longitude ({self.nx} x {self.dlon} deg)')

    def prep(self, a):
        """(..., ny, nx) field in the source order -> lat ascending, lon in [0, 360) order, float32."""
        a = np.asarray(a)[..., self.lon_idx]
        if self.flip_lat:
            a = a[..., ::-1, :]
        return a.astype('f4')

    def weights(self, lat, lon):
        fy = np.clip((lat - self.lats[0]) / self.dlat, 0, len(self.lats) - 1.000001)
        fx = np.mod(lon - self.lons[0], 360) / self.dlon
        j = fy.astype(int); i = fx.astype(int) % self.nx
        wy = fy - j; wx = fx - np.floor(fx)
        return j, i, (i + 1) % self.nx, wy, wx

    def interp(self, F, lev, lat, lon):
        """F (L, ny, nx); lev, lat, lon arrays of the same length -> values."""
        j, i0, i1, wy, wx = self.weights(lat, lon)
        a = F[lev, j, i0] * (1 - wx) + F[lev, j, i1] * wx
        b = F[lev, j + 1, i0] * (1 - wx) + F[lev, j + 1, i1] * wx
        return a * (1 - wy) + b * wy


def step(uv, t, lat, lon, lev, dt_s):
    """One midpoint step. uv(t, lev, lat, lon) -> (u, v) in m/s. Returns new lat, lon (lon unwrapped)."""
    def rates(la, lo, tt):
        u, v = uv(tt, lev, la, lo)
        c = np.maximum(np.cos(np.radians(la)), 0.05)
        return np.degrees(v / R), np.degrees(u / (R * c))
    dla, dlo = rates(lat, lon, t)
    mla = np.clip(lat + dla * dt_s / 2, -89.5, 89.5)
    dla, dlo = rates(mla, lon + dlo * dt_s / 2, t + dt_s / 7200)        # t in hours
    return np.clip(lat + dla * dt_s, -89.5, 89.5), lon + dlo * dt_s


def lap_metrics(track, dt_h, tropic_lat=-20.0, polar_lat=-60.0, max_days=None):
    """track: (N, 2) lat, unwrapped lon at dt_h spacing from launch. Southern-hemisphere launch assumed.
    -> dict: days to complete one lap (None if not), how far round it got, time north of tropic_lat
    (storm belt) and south of polar_lat (cold, dark in winter), and the latitude range."""
    lat, lon = track[:, 0], track[:, 1]
    d = np.abs(lon - lon[0])
    hit = np.nonzero(d >= LAP)[0]
    if len(hit):
        k = hit[0]
        f = (LAP - d[k - 1]) / max(d[k] - d[k - 1], 1e-9)
        lap_days = ((k - 1) + f) * dt_h / 24
        upto = k + 1
    else:
        lap_days, upto = None, len(lat)
    seg = lat[:upto]
    return dict(lap_days=None if lap_days is None else round(float(lap_days), 2),
                lap_frac=round(float(min(d.max(), LAP) / LAP), 3),
                tropics=round(float(np.mean(seg > tropic_lat)), 3),
                polar=round(float(np.mean(seg < polar_lat)), 3),
                lat_min=round(float(seg.min()), 1), lat_max=round(float(seg.max()), 1),
                east=bool(lon[min(upto, len(lon)) - 1] >= lon[0]))


def thin(track, every):
    """Track points for the map: lat, lon wrapped to [-180, 180), 1 decimal, every n-th point."""
    t = track[::every]
    return [[round(float(a), 1), round(float((b + 180) % 360 - 180), 1)] for a, b in t]
