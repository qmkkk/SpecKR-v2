"""Recoveries of Global and Centroid false positives at 95% ID recall."""

import argparse
import json
import numpy as np
from g3data import setup
from g3common import PROD, ARCHES


def recovery(a):
    _, masks, _, near_s, far_s = setup(a)
    rows = masks["full"]
    z = np.load(PROD / f"{a}-40-scores.npz")
    s_glob = z["Global"]
    s_cent = z["Centroid"]
    s_sw = z["SW"]
    z.close()
    iv = rows["val"]
    # 95% TPR thresholds on 50K InD val (lower 5% quantile)
    t_glob = np.sort(s_glob[iv])[round(0.05 * len(iv))]
    t_cent = np.sort(s_cent[iv])[round(0.05 * len(iv))]
    t_sw = np.sort(s_sw[iv])[round(0.05 * len(iv))]
    # Check Near-OOD (ssb_hard + ninco) and Far-OOD (inat, sun, places, texture)
    rec = {}
    for gname, dsets in (("near", near_s), ("far", far_s)):
        fa_glob_rates, rec_cent_rates, rec_sw_rates, add_sw_rates = [], [], [], []
        fpr_c_list, fpr_sw_list = [], []
        for ds in dsets:
            ix = rows[ds]
            # Falsely accepted by Global KPCA at 95% TPR: score > threshold
            fa_g = s_glob[ix] > t_glob
            rej_c = s_cent[ix] <= t_cent
            rej_sw = s_sw[ix] <= t_sw
            n_fa = max(1, int(fa_g.sum()))
            fa_glob_rates.append(float(fa_g.mean() * 100.0))
            rec_cent_rates.append(float((fa_g & rej_c).sum() / n_fa * 100.0))
            rec_sw_rates.append(float((fa_g & rej_sw).sum() / n_fa * 100.0))
            # Samples missed by BOTH Global KPCA and Centroid, but caught by Spectral Precision!
            fa_gc = fa_g & (~rej_c)
            add_sw_rates.append(float((fa_gc & rej_sw).sum() / max(1, int(fa_gc.sum())) * 100.0))
            fpr_c_list.append(float((~rej_c).mean() * 100.0))
            fpr_sw_list.append(float((~rej_sw).mean() * 100.0))
        rec[gname] = dict(
            glob_fpr95=float(np.mean(fa_glob_rates)),
            cent_fpr95=float(np.mean(fpr_c_list)),
            sw_fpr95=float(np.mean(fpr_sw_list)),
            delta_fpr_sw_vs_cent=float(np.mean(fpr_sw_list) - np.mean(fpr_c_list)),
            pct_glob_fa_caught_by_cent=float(np.mean(rec_cent_rates)),
            pct_glob_fa_caught_by_sw=float(np.mean(rec_sw_rates)),
            pct_remaining_caught_by_sw=float(np.mean(add_sw_rates)),
        )
    return rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arches", nargs="+", choices=ARCHES)
    print(json.dumps({a: recovery(a) for a in parser.parse_args().arches}, indent=2))
