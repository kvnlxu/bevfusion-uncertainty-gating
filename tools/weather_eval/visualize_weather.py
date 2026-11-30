"""Side-by-side pictures of what each weather filter does to the model inputs.

Loads one validation sample through the normal data pipeline (up to, not
including, WeatherDegradation), applies clean / fog / rain / snow with the same
transform and seed the experiments use, and writes:

  <out>/camera_grid.png    one camera view, rows = severities, cols = weather
  <out>/lidar_grid.png     top-down LiDAR, kept points dark, dropped points orange
  <out>/combined_s<sev>.png  camera row + LiDAR row at the first severity (slide-ready)
  <out>/cameras/<weather>_<sev>_cam<i>.jpg   the raw degraded images
  <out>/stats.json         kept points per condition

Example (on the pod, from the repo root):
  python tools/weather_eval/visualize_weather.py --severities 1.0 2.0
"""
import argparse
import copy
import glob
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tools.weather_eval.smoke_test import build_smoke_dataset  # noqa: E402
from tools.weather_eval.weather_degradation import WeatherDegradation  # noqa: E402

CAM_NAMES = ["front", "front right", "front left", "back", "back left", "back right"]
WEATHERS = ["clean", "fog", "rain", "snow"]
BG, TEXT, TEXT2 = "#FAFAF7", "#191919", "#666666"
KEPT, DROPPED = "#2b2b2b", "#f47230"


def default_config():
  preferred = REPO_ROOT / "work_dirs/weather_sweep/clean_000_both_s42/config.py"
  if preferred.exists():
    return str(preferred)
  found = sorted(glob.glob(str(REPO_ROOT / "work_dirs/weather_sweep/*/config.py")))
  if not found:
    raise SystemExit("No generated config found; pass --config work_dirs/.../config.py")
  return found[0]


def load_inputs(ds, index):
  """Run the pipeline up to (not including) WeatherDegradation."""
  results = ds.get_data_info(index)
  if hasattr(ds, "pre_pipeline"):
    ds.pre_pipeline(results)
  for t in ds.pipeline.transforms:
    name = type(t).__name__
    if name == "WeatherDegradation":
      return results
    results = t(results)
    if name == "LoadPointsFromMultiSweeps" and not any(
        type(u).__name__ == "WeatherDegradation" for u in ds.pipeline.transforms):
      return results
  raise SystemExit("Pipeline has no WeatherDegradation or LoadPointsFromMultiSweeps step")


def to_rgb(img, bgr):
  arr = np.asarray(img) if isinstance(img, Image.Image) else np.asarray(img)
  if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
    arr = np.transpose(arr, (1, 2, 0))
  arr = np.clip(arr, 0, 255).astype(np.uint8)
  if bgr and not isinstance(img, Image.Image):
    arr = arr[..., ::-1]
  return arr


def apply(base, weather, severity, seed):
  r = copy.deepcopy(base)
  if weather == "clean":
    return r
  return WeatherDegradation(weather=weather, severity=severity, seed=seed).transform(r)


def lidar_panel(ax, xyz_all, keep, rng_m, title, sub):
  sel = (np.abs(xyz_all[:, 0]) < rng_m) & (np.abs(xyz_all[:, 1]) < rng_m)
  dropped = sel & ~keep
  kept = sel & keep
  ax.scatter(xyz_all[dropped, 0], xyz_all[dropped, 1], s=0.15, c=DROPPED, alpha=0.35, linewidths=0)
  ax.scatter(xyz_all[kept, 0], xyz_all[kept, 1], s=0.15, c=KEPT, alpha=0.6, linewidths=0)
  for rr in (20, 40):
    ax.add_patch(plt.Circle((0, 0), rr, fill=False, ec="#c9c9c4", lw=0.8, ls="--"))
    ax.text(rr * 0.71, rr * 0.71, f"{rr} m", fontsize=7, color=TEXT2)
  ax.plot(0, 0, marker="^", color="#257de0", ms=6)
  ax.set_xlim(-rng_m, rng_m); ax.set_ylim(-rng_m, rng_m); ax.set_aspect("equal")
  ax.set_xticks([]); ax.set_yticks([])
  for s in ax.spines.values(): s.set_color("#d8d8d3")
  ax.set_title(title, fontsize=11, color=TEXT, loc="left", weight="bold")
  ax.text(0.02, 0.02, sub, transform=ax.transAxes, fontsize=8.5, color=TEXT2,
          bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--config", default=None, help="Any generated weather config (pipeline is reused)")
  p.add_argument("--index", type=int, default=0, help="Validation sample index")
  p.add_argument("--severities", type=float, nargs="+", default=[1.0])
  p.add_argument("--cam", type=int, default=0, help="Camera index (0 = front)")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--range", type=float, default=50.0, help="LiDAR plot half-width (m)")
  p.add_argument("--bgr", action="store_true", help="Images are BGR arrays (not PIL)")
  p.add_argument("--out", default="work_dirs/weather_viz")
  args = p.parse_args()

  cfg = args.config or default_config()
  print(f"Config: {cfg}")
  ds = build_smoke_dataset(cfg)
  base = load_inputs(ds, args.index)
  token = str(base.get("token") or base.get("sample_idx") or args.index)
  xyz = base["points"].tensor[:, :3].cpu().numpy()
  print(f"Sample {args.index} ({token}): {len(xyz)} LiDAR points, {len(base['img'])} images")

  out = Path(args.out); (out / "cameras").mkdir(parents=True, exist_ok=True)
  conds = {}
  for sev in args.severities:
    for w in WEATHERS:
      r = apply(base, w, sev, args.seed)
      imgs = [to_rgb(im, args.bgr) for im in r["img"]]
      pts = r["points"].tensor[:, :3].cpu().numpy()
      # WeatherDegradation keeps a subset in original order, so match by row.
      keep = np.zeros(len(xyz), dtype=bool)
      if w == "clean":
        keep[:] = True
      else:
        # Recompute the same mask the transform used (deterministic RNG stream).
        from tools.weather_eval.weather_degradation import lidar_keep, rng_for
        keep = lidar_keep(xyz, w, sev, rng_for(args.seed, token, f"{w}-lidar"))
        if keep.sum() != len(pts):
          print(f"  note: mask size {keep.sum()} != transform output {len(pts)}; "
                "sample key may differ, plotting kept points only")
          keep = None
      conds[(w, sev)] = dict(imgs=imgs, pts=pts, keep=keep)
      for i, im in enumerate(imgs):
        Image.fromarray(im).save(out / "cameras" / f"{w}_{int(sev * 100):03d}_cam{i}.jpg", quality=92)
      print(f"  {w:5s} s={sev:.1f}: kept {len(pts)}/{len(xyz)} points ({100 * len(pts) / len(xyz):.1f}%)")

  plt.rcParams.update({"figure.facecolor": BG, "font.family": "DejaVu Sans"})
  ncol, nrow = len(WEATHERS), len(args.severities)
  cam = args.cam

  def cam_title(w, sev):
    return "clean" if w == "clean" else f"{w}, severity {sev:g}"

  # Camera grid
  fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.6 * nrow + 0.6), squeeze=False)
  for ri, sev in enumerate(args.severities):
    for ci, w in enumerate(WEATHERS):
      ax = axes[ri][ci]
      ax.imshow(conds[(w, sev)]["imgs"][cam]); ax.set_xticks([]); ax.set_yticks([])
      for s in ax.spines.values(): s.set_visible(False)
      ax.set_title(cam_title(w, sev), fontsize=11, color=TEXT, loc="left", weight="bold")
  fig.suptitle(f"Camera ({CAM_NAMES[cam] if cam < 6 else cam}) under each weather filter",
               x=0.01, ha="left", fontsize=14, color=TEXT, weight="bold")
  fig.tight_layout()
  fig.savefig(out / "camera_grid.png", dpi=180, bbox_inches="tight", facecolor=BG); plt.close(fig)

  # LiDAR grid
  fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.75 * nrow + 0.6), squeeze=False)
  stats = {}
  for ri, sev in enumerate(args.severities):
    for ci, w in enumerate(WEATHERS):
      c = conds[(w, sev)]
      n = len(c["pts"])
      sub = f"{n:,} of {len(xyz):,} points kept ({100 * n / len(xyz):.0f}%)"
      stats[f"{w}_{sev:g}"] = dict(kept=int(n), total=int(len(xyz)), fraction=n / len(xyz))
      if c["keep"] is not None:
        lidar_panel(axes[ri][ci], xyz, c["keep"], args.range, cam_title(w, sev), sub)
      else:
        lidar_panel(axes[ri][ci], c["pts"], np.ones(n, bool), args.range, cam_title(w, sev), sub)
  fig.suptitle("LiDAR, top-down (dark = kept, orange = dropped, blue = ego car)",
               x=0.01, ha="left", fontsize=14, color=TEXT, weight="bold")
  fig.tight_layout()
  fig.savefig(out / "lidar_grid.png", dpi=180, bbox_inches="tight", facecolor=BG); plt.close(fig)

  # Combined, first severity: camera row over LiDAR row
  sev = args.severities[0]
  fig = plt.figure(figsize=(4.2 * ncol, 7.4))
  gs = fig.add_gridspec(2, ncol, height_ratios=[2.45, 4.2], hspace=0.12, wspace=0.05)
  for ci, w in enumerate(WEATHERS):
    c = conds[(w, sev)]
    ax = fig.add_subplot(gs[0, ci]); ax.imshow(c["imgs"][cam]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(cam_title(w, sev), fontsize=12, color=TEXT, loc="left", weight="bold")
    ax2 = fig.add_subplot(gs[1, ci])
    n = len(c["pts"])
    sub = f"{n:,} points kept ({100 * n / len(xyz):.0f}%)"
    if c["keep"] is not None:
      lidar_panel(ax2, xyz, c["keep"], args.range, "", sub)
    else:
      lidar_panel(ax2, c["pts"], np.ones(n, bool), args.range, "", sub)
  fig.text(0.005, 0.66, "camera", rotation=90, va="center", fontsize=11, color=TEXT2)
  fig.text(0.005, 0.27, "LiDAR (top-down)", rotation=90, va="center", fontsize=11, color=TEXT2)
  fig.savefig(out / f"combined_s{int(sev * 100):03d}.png", dpi=180, bbox_inches="tight", facecolor=BG)
  plt.close(fig)

  (out / "stats.json").write_text(json.dumps(dict(sample=token, index=args.index, cam=cam, conditions=stats), indent=2))
  print(f"Wrote {out}/camera_grid.png, lidar_grid.png, combined_s{int(sev * 100):03d}.png, cameras/, stats.json")


if __name__ == "__main__":
  main()
