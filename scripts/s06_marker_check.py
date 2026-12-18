# Stage 1c, step s06 (HPC, env "bufr"): the reviewer's check 1, advected markers.
# Markers are seeded on cloud at 00:10 UTC and moved with the stage-1b TV-L1 flows, step by step over the six
# 10-min slots 00:10 ... 01:00 (x_{k+1} = x_k + f_{k,k+1}(x_k)). If the flow is right, a marker stays on the same
# cloud feature, so the brightness under it changes little. Compared with markers that do not move (persistence).
#   upper markers: B13 < 235 K, moved with the selected upper flow (B13) on B13 images
#   lower markers: B13 > 270 K and B03 albedo > 0.35 (warm, bright = low cloud), moved with the B03 flow on B03
# Outputs
#   output/tables/s06_marker_stats.csv   per day, layer, setting, step: median |I(x_k,t_k) - I(x_0,t_0)|
#   output/figures/s06_markers_{day}.gif one 6 x 6 deg window per period (most cirrus + low cloud)
#   output/figures/s06_tracks_{day}.png  marker tracks over 50 min, 300 dpi
# Usage: python s06_marker_check.py [n_workers]
import sys
from multiprocessing import Pool

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import s04_tvl1_v2 as S

SLOTS = ("0010", "0020", "0030", "0040", "0050", "0100")
SETTINGS = {  # stage-1b selections (s05_selected.csv) + the near-tie for the upper layer
    "upper_sel": dict(ch="B13", norm="pct", lam=0.03, sc=7, wp=10),
    "upper_alt": dict(ch="B13", norm="pct", lam=0.08, sc=5, wp=5),
    "lower_sel": dict(ch="B03", norm="pct", lam=0.3, sc=5, wp=5),
}
SPACING = 12                       # marker seed spacing, px (0.24 deg)
WIN = 300                          # animation window, px (6 deg)
FIG = C.OUT / "figures"


def masks(b13, b03):
    up = b13 < 235.0
    lo = (b13 > 270.0) & (b03 > 0.35)
    return up, lo


def seeds(mask, margin=C.MARGIN_PX):
    ny, nx = mask.shape
    r, q = np.mgrid[margin:ny - margin:SPACING, margin:nx - margin:SPACING]
    r, q = r.ravel().astype(np.float32), q.ravel().astype(np.float32)
    ok = mask[r.astype(int), q.astype(int)]
    return r[ok], q[ok]


def advect(flows, r, q):
    R, Q = [r], [q]
    for f in flows:
        dq, dr = S.at(f[..., 0], R[-1], Q[-1]), S.at(f[..., 1], R[-1], Q[-1])
        R.append(R[-1] + dr)
        Q.append(Q[-1] + dq)
    return np.array(R), np.array(Q)


def day_task(day):
    raw = {s: {ch: S.load(day, s, v)[0] for ch, v in S.CHANNELS.items()} for s in SLOTS}
    _, lat, lon = S.load(day, SLOTS[0], "tbb_13")
    up, lo = masks(raw[SLOTS[0]]["B13"], raw[SLOTS[0]]["B03"])
    rows, tracks = [], {}
    for key, c in SETTINGS.items():
        imgs = [S.normalise(raw[s][c["ch"]], c["ch"], c["norm"]) for s in SLOTS]
        flows = [S.flow(imgs[k], imgs[k + 1], c) for k in range(len(SLOTS) - 1)]
        r0, q0 = seeds(up if key.startswith("upper") else lo)
        R, Q = advect(flows, r0, q0)
        tracks[key] = (R, Q)
        ny, nx = imgs[0].shape
        i0 = S.at(imgs[0], r0, q0)
        for k in range(1, len(SLOTS)):
            inside = (R[k] > 2) & (R[k] < ny - 3) & (Q[k] > 2) & (Q[k] < nx - 3)
            dm = np.abs(S.at(imgs[k], R[k], Q[k]) - i0)[inside]          # moved with the flow
            ds = np.abs(S.at(imgs[k], r0, q0) - i0)                        # persistence (marker stays)
            rows.append(dict(day=f"{day:%Y-%m-%d}", setting=key, step_min=10 * k, n=int(inside.sum()),
                             med_moved=float(np.median(dm)) if len(dm) else np.nan,
                             med_static=float(np.median(ds)) if len(ds) else np.nan,
                             disp_px=float(np.median(np.hypot(R[k] - r0, Q[k] - q0)))))
    return day, rows, tracks, raw, up, lo, lat, lon


def best_window(up, lo):
    """6 x 6 deg window with the most pixels of both cirrus and low cloud (min of the two counts)."""
    cu, cl = cv2.integral(up.astype(np.uint8)), cv2.integral(lo.astype(np.uint8))
    ny, nx = up.shape
    best, arg = -1, (0, 0)
    for r in range(C.MARGIN_PX, ny - WIN - C.MARGIN_PX, 20):
        for q in range(C.MARGIN_PX, nx - WIN - C.MARGIN_PX, 20):
            s = [int(I[r + WIN, q + WIN] - I[r, q + WIN] - I[r + WIN, q] + I[r, q]) for I in (cu, cl)]
            if min(s) > best:
                best, arg = min(s), (r, q)
    return arg


def plot_day(day, tracks, raw, up, lo, lat, lon):
    r0w, q0w = best_window(up, lo)
    sl = (slice(r0w, r0w + WIN), slice(q0w, q0w + WIN))
    ext = [lon[q0w], lon[q0w + WIN - 1], lat[r0w + WIN - 1], lat[r0w]]
    if lat[0] < lat[-1]:
        ext[2], ext[3] = lat[r0w], lat[r0w + WIN - 1]
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])

    def ll(R, Q):
        return lon[0] + Q * dlon, lat[0] - R * dlat * np.sign(lat[0] - lat[-1])

    def inwin(R, Q):
        return (R[0] >= r0w) & (R[0] < r0w + WIN) & (Q[0] >= q0w) & (Q[0] < q0w + WIN)

    panels = [("B13", "upper_sel", "B13 10.4 µm, upper-layer markers (B13 flow)", "gray_r", (190, 300)),
              ("B03", "lower_sel", "B03 0.64 µm, lower-layer markers (B03 flow)", "gray", (0, 1.0))]
    frames = []
    for k, s in enumerate(SLOTS):
        fig, axs = plt.subplots(1, 2, figsize=(11, 5.4), dpi=100)
        for ax, (ch, key, title, cmap, (vmin, vmax)) in zip(axs, panels):
            ax.imshow(raw[s][ch][sl], extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
            R, Q = tracks[key]
            m = inwin(R, Q)
            x0, y0 = ll(R[0][m], Q[0][m])
            xk, yk = ll(R[k][m], Q[k][m])
            ax.plot(x0, y0, "o", ms=2.5, mfc="none", mec="cyan", mew=0.6, label="start position (00:10)")
            ax.plot(xk, yk, "o", ms=3, color="red", label="advected marker")
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(min(ext[2:]), max(ext[2:]))
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
        axs[0].legend(loc="lower left", fontsize=8, framealpha=0.8)
        fig.suptitle(f"{day:%Y-%m-%d} {s[:2]}:{s[2:]} UTC  (+{10 * k} min)", fontsize=12)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    from PIL import Image
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(FIG / f"s06_markers_{day:%Y%m%d}.gif", save_all=True, append_images=ims[1:], duration=900, loop=0)

    # static: tracks over 50 min on the last image, 300 dpi
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, (ch, key, title, cmap, (vmin, vmax)) in zip(axs, panels):
        ax.imshow(raw[SLOTS[-1]][ch][sl], extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        R, Q = tracks[key]
        m = inwin(R, Q)
        X, Y = ll(R[:, m], Q[:, m])
        ax.plot(X, Y, "-", color="yellow", lw=0.8)
        ax.plot(X[-1], Y[-1], "o", ms=2.5, color="red")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(min(ext[2:]), max(ext[2:]))
        ax.set_title(title + "\ntracks 00:10-01:00, image at 01:00", fontsize=9)
        ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    fig.tight_layout()
    fig.savefig(FIG / f"s06_tracks_{day:%Y%m%d}.png", dpi=300)
    plt.close(fig)


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    FIG.mkdir(parents=True, exist_ok=True)
    days = [d for per, (d0, d1) in C.PERIODS.items() for d in pd.date_range(d0, d1)]
    rows, keep = [], {}
    with Pool(nw) as pool:
        for day, r, tracks, raw, up, lo, lat, lon in pool.imap_unordered(day_task, days):
            rows += r
            n = min(up.sum(), lo.sum())
            per = [p for p, (d0, d1) in C.PERIODS.items() if pd.Timestamp(d0) <= day <= pd.Timestamp(d1)][0]
            if per not in keep or n > keep[per][0]:
                keep[per] = (n, day)
            if day == keep[per][1]:
                plot_day(day, tracks, raw, up, lo, lat, lon)
            print(f"  {day:%Y-%m-%d} done", flush=True)
    best = {f"{d:%Y%m%d}" for n, d in keep.values()}
    for f in list(FIG.glob("s06_markers_*.gif")) + list(FIG.glob("s06_tracks_*.png")):
        if f.stem.split("_")[-1] not in best:                              # an earlier "best so far" day
            f.unlink()
    df = pd.DataFrame(rows).sort_values(["setting", "day", "step_min"])
    df.to_csv(C.TABLES / "s06_marker_stats.csv", index=False)
    sm = (df.groupby(["setting", "step_min"])[["n", "med_moved", "med_static", "disp_px"]].median()
          .assign(reduction=lambda d: 1 - d.med_moved / d.med_static))
    sm.to_csv(C.TABLES / "s06_marker_summary.csv")
    print(sm.round(3).to_string())
    print("figures kept (best day per period):", {p: f"{d:%Y-%m-%d}" for p, (n, d) in keep.items()})


if __name__ == "__main__":
    main()
