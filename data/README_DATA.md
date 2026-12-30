# Dataset and retrieval instructions

**Dataset:** NASA Exoplanet Archive, *Kepler Objects of Interest (KOI) cumulative table*
**DOI:** 10.26133/NEA4 · **Archive:** https://exoplanetarchive.ipac.caltech.edu
**File used:** `raw/koi_cumulative_2026-12-12.csv` (downloaded 12 Dec 2026, 22:41; 9,564 rows × 49 columns)

## How to download it yourself
1. Open this link in a browser. It runs the archive's TAP query and returns a CSV:
   `https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+cumulative&format=csv`
   Or use the archive website: *Data → Kepler → KOI Table (Cumulative list) → Download Table → CSV, all columns*.
2. Save it as `data/raw/koi_cumulative_2026-12-12.csv`, or change `RAW_CSV` in `src/config.py`.
3. Run the notebook from the top.

**Note:** the archive is updated over time. A new download may have slightly different row counts, and some CANDIDATEs may have become CONFIRMED or FALSE POSITIVE. The included file is the exact one used for all reported results.

## Columns used
`koi_disposition` (target: CONFIRMED / FALSE POSITIVE / CANDIDATE), `kepid` (star ID, used only for the split) and 12 features:
`koi_period, koi_duration, koi_depth, koi_prad, koi_teq, koi_insol, koi_impact, koi_model_snr, koi_steff, koi_slogg, koi_srad, koi_kepmag`.
All other columns were removed. The reasons are listed in `src/config.py` (`DROPPED`) and in notebook section 3.
