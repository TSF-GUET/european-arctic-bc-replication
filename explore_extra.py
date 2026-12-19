"""Exploratory computation for the extra experiments.

This script only prints real statistics computed from the DiD panel. It checks
the region assignment, the treated-region-specific two-by-two effects, the
treated-control pairing matrix, and the wave/ice environmental gradients.
"""

import numpy as np
import pandas as pd

PANEL = r"C:\Users\Administrator\Desktop\arctic_agent\outputs\euarc_did_panel.parquet"

REGIONS = {
    "LONGYEAR": dict(lon=(13.5, 17.5), lat=(77.5, 78.75), treated=1),
    "NORTHCAPE": dict(lon=(22.5, 25.5), lat=(71.0, 72.0), treated=1),
    "NORWEGIAN_SEA": dict(lon=(6.0, 8.0), lat=(65.5, 66.5), treated=0),
    "LOFOTEN_WEST": dict(lon=(9.5, 12.0), lat=(66.0, 67.0), treated=0),
}


def assign_region(lat, lon):
    for name, box in REGIONS.items():
        lo, hi = box["lon"]
        la, lb = box["lat"]
        if lo <= lon <= hi and la <= lat <= lb:
            return name
    return "OTHER"


def twobytwo(part):
    t = part[part.treated == 1]
    c = part[part.treated == 0]
    t_change = t[t.post == 1].y.mean() - t[t.post == 0].y.mean()
    c_change = c[c.post == 1].y.mean() - c[c.post == 0].y.mean()
    return t_change - c_change


def main():
    df = pd.read_parquet(PANEL)
    df["treated"] = df["treated"].astype(int)
    df["post"] = df["post"].astype(int)
    df["region"] = [assign_region(la, lo) for la, lo in zip(df.latitude, df.longitude)]
    sub = df.dropna(subset=["y"]).copy()

    print("=== region assignment (cell counts) ===")
    cells = df.groupby("region").unit_id.nunique()
    print(cells)
    print("total cells:", df.unit_id.nunique())

    print("\n=== region pre/post means and counts ===")
    for name in REGIONS:
        part = sub[sub.region == name]
        pre = part[part.post == 0].y.mean()
        post = part[part.post == 1].y.mean()
        print(f"{name:15s} treated={part.treated.iloc[0]} n={len(part):6d} "
              f"pre={pre:7.3f} post={post:7.3f} change={post-pre:+.3f}")

    print("\n=== treated-region effects versus all controls ===")
    controls = sub[sub.treated == 0]
    for name in ("LONGYEAR", "NORTHCAPE"):
        treat = sub[sub.region == name]
        effect = twobytwo(pd.concat([treat, controls]))
        print(f"{name:15s} vs all controls: 2x2 = {effect:+.4f}")

    print("\n=== treated-control pairing matrix ===")
    for tname in ("LONGYEAR", "NORTHCAPE"):
        for cname in ("NORWEGIAN_SEA", "LOFOTEN_WEST"):
            part = sub[sub.region.isin([tname, cname])]
            print(f"{tname:10s} - {cname:15s}: 2x2 = {twobytwo(part):+.4f}")

    print("\n=== environmental gradients ===")
    for cov in ("swh", "sic"):
        ok = sub.dropna(subset=[cov])
        slope, intercept = np.polyfit(ok[cov], ok.y, 1)
        corr = np.corrcoef(ok[cov], ok.y)[0, 1]
        print(f"{cov}: n={len(ok)} slope={slope:+.4f} corr={corr:+.4f} "
              f"range=({ok[cov].min():.3f},{ok[cov].max():.3f})")
        nz = (ok[cov] > 0).mean()
        print(f"   nonzero share={nz:.3f}")

    print("\n=== statsmodels availability ===")
    try:
        import statsmodels  # noqa
        print("statsmodels available", statsmodels.__version__)
    except Exception as exc:
        print("statsmodels NOT available:", exc)


if __name__ == "__main__":
    main()
