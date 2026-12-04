# Stratolaunch forecast

A daily launch forecast for two balloon launch sites in WA: **Northam Airport** and **Merredin Airport**. Switch between them at the top of the page.

After every GFS model run (4× a day: about **01:20, 07:20, 13:20 and 19:20 AWST**), GitHub runs the forecast on its own servers and updates the site. If NOAA hasn't finished publishing a new run yet, the job stops after a minute and keeps the current forecast. For each of the next ~16 mornings it shows:

- **🎈 Burst flight:** a **GO / MARGINAL / NO-GO** rating for a launch 15 minutes before sunrise, with:
  - predicted landing spot and flight path
  - launch wind and gusts
  - fog risk
  - rain and storm risk
- **🛰️ Floating flight:** the same dawn launch, but the balloon climbs to 20 km and drifts with the wind for up to the full 16-day forecast. There is no station-keeping. Every hour along the drift, the model asks: *if we cut down now, where would the payload land?* The site shows:
  - how long you can float before the **last safe cut-down**, meaning the payload still lands on land within 300 km
  - when that cut-down is (local time)
  - an hour-by-hour green/red cut-down timeline
  - the same at 18 and 22 km, because the real float height is never exact

  All three heights are flown, and the site shows the one that can float longest. GOOD means at least 24 h of float, FAIR 6–24 h. The launch weather limits from burst mode apply too: marginal weather caps the day at FAIR, and NO-GO weather makes it NO-GO. Floating is forecast-only (no history cards).
- **📈 How each day's forecast has changed:** every run is saved, so you can watch a date's prediction settle as the day gets closer.

## Coverage (radio link and cameras)

Click **📡 Coverage** above the map, in either BURST FLIGHT or FLOATING FLIGHT, to follow the selected day's flight. Drag the slider on the map, or press ▶ to play the flight. Results and equipment settings appear next to the map, and the charts below show the whole flight. Click the button again to turn it off. The page shows:
- **Radio link:** the area on the ground where the balloon can be received, with darker blue for a stronger signal. It uses the link budget (power, antenna gains, receiver sensitivity, losses and the margin you want to keep) and the radio horizon over the curved Earth, with a minimum elevation angle for the ground antenna. The ground station table and chart show the link margin to the launch site, any stations in `config.yaml`, and stations you add by clicking the map.
- **Camera or sensor pointing straight down:** the footprint on the ground now, the size of one pixel on the ground, and the strip imaged so far. Parts of the flight where a pixel is coarser than your limit are left out of the strip.

The defaults are generic examples in `coverage:` in `config.yaml`: LoRa 915 MHz, APRS 145 MHz, a 2.4 GHz video link, a 640×512 thermal camera and a 12 MP RGB camera. Change any number on the page to try your own equipment, or add permanent presets in `config.yaml`. The model doesn't include terrain shadowing, antenna patterns or payload rotation (the footprint is drawn north-up).

## Picoballoon (round the world)

The PICOBALLOON tab plans a launch for a foil picoballoon (a party balloon with a solar tracker) that floats at
about 9–12 km in the subtropical jet, aiming for a lap around the globe.

- **Launch slots**: 08:00 and 14:00 local for the next 7 days (`pico` in `config.yaml`). The plan is made once a
  day (the 19:20 AWST run) and by any run started by hand; the other runs reuse it.
- **Launch weather** from GFS over the site: wind, gusts, rain, storms (CAPE) and icing cloud on the climb
  (humidity in the layer between 0 and −20 °C, where a slow foil balloon picks up ice).
- **Tracks**: each slot is flown at a fixed pressure level through GFS 1° (300/250/200 hPa, 16 days) and through
  the 31-member GEFS ensemble (250 hPa, 25 days; GEFS 00Z runs reach 35 days). The card shows the share of
  ensemble runs that lap within 16 days, the typical lap time, and how many runs stray into the storm belt
  (north of 20°S) or the polar region (south of 60°S).
- **Season**: `forecast/pico_season.py` launches every day of 2021–2025 through ERA5 and flies each balloon
  30 days; the chart shows the chance of a lap by launch month, and clicking a month draws past tracks.
  It is a one-off: run the workflow "Picoballoon season study" by hand if the model changes.

Data come from NOAA's open buckets on AWS (only the needed GRIB messages are downloaded). Simplifications: the
balloon stays on one pressure level (real foil balloons sink a little at night), the climb is not flown, and
icing, storms and leaks are flagged, not modelled.

## No-landing zones

The landing (burst) or cut-down landing (floating) is **NO-GO** inside any of these zones, which are drawn in red on the map:
- **Perth metro and coastal suburbs:** from Guilderton to Mandurah/Dawesville, from the coast to the Darling Scarp.
- **Darling Range forest:** the Perth Hills, Mundaring, Avon Valley NP, Dwellingup and Collie.
- **Towns:** circles around the wheatbelt and regional towns, plus Bunbury and Kalgoorlie.

They are rough outlines. Check them on the map and adjust `avoid_zones` in `config.yaml`.

## Days 16–30: history window

Past the forecast (which reaches 15 or 16 dawns, depending on the model run), the site shows **history cards**: the same dawn launch flown through ERA5 reanalysis weather for the same calendar date in each of the previous 5 years. Each card shows how many years it would have been GO, plus the typical and range of landing distances. Click a card for the year-by-year list.

A separate daily job (`.github/workflows/history.yml`, 10:30 Perth time) downloads only the date that newly enters the window, so the window always reaches 30 days ahead. **It needs your Copernicus key:** in GitHub, **Settings → Secrets and variables → Actions → New repository secret**, name `CDSAPI_KEY`, value = the key from your `.cdsapirc` file (the part after `key:`). Without the secret the job skips quietly.

## Flight settings and burst calculator (on the website)

- **Flight settings:** sliders for ascent rate, landing speed and burst altitude. Every landing is recalculated in your browser from a coarser (1°) copy of the same forecast winds. Defaults come from `config.yaml` (5 m/s up, 5 m/s landing, 33,500 m burst), and nothing you try on the page is saved.
- **Burst altitude calculator:** pick a Kaymont balloon (1000–3000 g) or enter a custom one, enter the payload mass and gas, and fill by target ascent rate or neck lift. It gives burst altitude, ascent rate, neck lift and time to burst, using the same method as the CUSF burst calculator. **Use this…** pushes the result into the flight settings.
- **Map background:** switch between Dark / Streets / Satellite (top-right). If one provider is blocked, the next one loads automatically. To use your own tile service with an API key, set `map.custom_tiles_url` in `config.yaml`.

## How confident is it?

| Days ahead | Confidence | Use it for |
|---|---|---|
| 1–3 | high | final go/no-go, recovery planning |
| 4–7 | medium | choosing the launch day |
| 8–16 | low (shown faded) | spotting promising periods |

## Changing the rules

Edit **`config.yaml`** on GitHub (pencil icon) and commit. The site rebuilds automatically within a few minutes. You can change:
- the landing, wind, fog, rain and storm limits
- the climb rate, burst height and fall speed
- the launch time relative to sunrise
- the floating altitude, the extra heights to compare, the 300 km limit and the GOOD/FAIR hours (`float_mode`)
- places the balloon should not land (`avoid_zones`: polygons or circles)
- the launch sites (`site` and `other_sites`)

## Running it by hand

- **On GitHub:** **Actions → Daily launch forecast → Run workflow**.
- **Locally:**
  ```
  pip install -r requirements.txt
  python -m forecast.run            # latest GFS run, 16 days
  python -m forecast.run --site-only   # rebuild the page from saved data
  python -m tests.synthetic         # offline test with fake forecast data (needs: pip install eccodes)
  ```
  The page is written to `site/index.html`.

## Where the numbers come from

- **Forecast:** NOAA GFS 0.25°, the newest complete run, downloaded as a small area around the site from NOMADS. All 31 GFS pressure levels from 1000 to 3 hPa (surface to ~40 km), plus the surface fields (model terrain height, visibility, 2 m temperature and dew point, 10 m wind, gusts, precipitation rate, CAPE, cloud).
- **Second model (burst flights, first ~10 days):** ECMWF IFS open data (0.25°, CC-BY-4.0), downloaded with ECMWF's `ecmwf-opendata` client. Only the fields needed are fetched, cropped to our area and kept until ECMWF publishes a new run (00Z and 12Z). The open data has no levels between 50 and 10 hPa, so the ECMWF trajectory uses ECMWF winds below 18 km and GFS above 20 km, blended in between. The map shows both landings (GFS black, ECMWF purple). A day becomes MARGINAL when the two landings are more than 25 km apart, or when ECMWF's landing breaks a landing rule (`forecast.ecmwf` in `config.yaml`). If ECMWF can't be reached, the GFS forecast runs as usual.
- **Trajectory:** ascent at a constant rate to burst height, then a parachute descent whose fall speed scales with 1/√(air density), using the US Standard Atmosphere 1976 (the same approach as the CUSF/SondeHub predictor). The flight ends at the model terrain height under the balloon, not at the launch-site height. Settings come from the 13 Oct 2026 flight.
- **Fog risk:** a rule of thumb. It's "high" when model visibility is under 1 km, or the air is saturated (dew-point gap ≤ 1 °C) and calm. It's "moderate" when visibility is under 5 km or the air is nearly saturated with light wind.
- **Landing over the ocean:** checked against a simplified WA coastline.

**Limits:**
- Single-model forecast with no ensemble yet.
- Simple balloon model.
- The fog rule hasn't yet been checked against observations.
- The website is public, so keep internal information out of this repo.

## Setup (one time)

**Settings → Pages → Build and deployment → Source: GitHub Actions.** Then run the workflow once from the Actions tab.
