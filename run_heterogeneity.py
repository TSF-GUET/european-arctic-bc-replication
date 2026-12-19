"""Region-specific heterogeneity estimates with clustered standard errors.

For the full sample and for each treated region paired with all controls, an
OLS model of speed on the treated indicator, the post indicator, and their
interaction is fitted with standard errors clustered at the cell level. The
interaction is the two-by-two treatment effect. Results are printed and saved
to ``outputs/heterogeneity_results.csv`` for the figure.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

PANEL = Path(r"C:\Users\Administrator\Desktop\arctic_agent\outputs\euarc_did_panel.parquet")
OUT = PANEL.parent / "heterogeneity_results.csv"

REGIONS = {
    "LONGYEAR": dict(lon=(13.5, 17.5), lat=(77.5, 78.75)),
    "NORTHCAPE": dict(lon=(22.5, 25.5), lat=(71.0, 72.0)),
}


def assign_region(lat, lon):
    for name, box in REGIONS.items():
        lo, hi = box["lon"]
        la, lb = box["lat"]
        if lo <= lon <= hi and la <= lat <= lb:
            return name
    return "CONTROL"


def estimate(part, label):
    model = smf.ols(
        "y ~ treated + post + treated:post", data=part
    ).fit(cov_type="cluster", cov_kwds={"groups": part["unit_id"]})
    low, high = model.conf_int().loc["treated:post"]
    return dict(
        sample=label,
        effect=model.params["treated:post"],
        se=model.bse["treated:post"],
        ci_low=low,
        ci_high=high,
        pvalue=model.pvalues["treated:post"],
        nobs=int(model.nobs),
        cells=part.unit_id.nunique(),
    )


def main():
    df = pd.read_parquet(PANEL)
    df["treated"] = df["treated"].astype(int)
    df["post"] = df["post"].astype(int)
    df["region"] = [assign_region(la, lo) for la, lo in zip(df.latitude, df.longitude)]
    sub = df.dropna(subset=["y"]).copy()

    rows = [estimate(sub, "Overall")]
    controls = sub[sub.region == "CONTROL"]
    for name in REGIONS:
        treat = sub[sub.region == name]
        rows.append(estimate(pd.concat([treat, controls]), name))

    result = pd.DataFrame(rows)
    result.to_csv(OUT, index=False)
    print(result.round(4).to_string(index=False))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
