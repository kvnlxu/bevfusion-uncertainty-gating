"""Bird's-eye-view detections: released BEVFusion vs the gated model, per weather.

For one validation sample and each condition (default: clean, fog 1.0, fog 2.0,
rain 1.0, snow 1.0), runs both checkpoints and draws, top-down:
  - the LiDAR points the model received (after weather dropout), grey
  - ground-truth boxes, green outline
  - predicted boxes above --score-thr, blue (released) / teal (gated)
  - for the gated model, its camera gate map w_cam as a background heatmap
Each panel reports objects found (prediction of the same class within 2 m of a
ground-truth centre) and extra predictions.

Writes to --out (default work_dirs/weather_viz/predictions):
  bev_predictions.png   rows = conditions, columns = released | gated
  bev_<cond>.png        one row per condition, slide-sized
  predictions.json      boxes, scores and match counts per panel

Run on the pod from the repo root (about 1-2 min):
  python tools/weather_eval/visualize_predictions.py
If the gate heatmap looks rotated against the points, add --gate-transpose.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmcv.runner import load_checkpoint, wrap_fp16_model  # noqa: E402
from torch.utils.data import Subset  # noqa: E402

from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

HERE = Path(__file__).resolve().parent
BG, TEXT, TEXT2 = "#FAFAF7", "#191919", "#666666"
GT_COL, BASE_COL, GATE_COL, PTS = "#1f9d55", "#257de0", "#00a383", "#9a9a95"
PC_RANGE = 54.0  # BEV grid covers +-54 m (swint_v0p075 config)


def parse_args():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--index", type=int, default=0, help="Validation sample index")
  p.add_argument("--conditions", nargs="+",
                 default=["clean:0", "fog:1.0", "fog:2.0", "rain:1.0", "snow:1.0"],
                 help="weather:severity pairs")
  p.add_argument("--baseline-ckpt", default="pretrained/bevfusion-det.pth")
  p.add_argument("--gated-ckpt", default="work_dirs/gate/spatial_sup10/latest.pth")
  p.add_argument("--ann-file", default="data/nuscenes/nuscenes_infos_val_radar.pkl")
  p.add_argument("--score-thr", type=float, default=0.3)
  p.add_argument("--seed", type=int, default=42, help="Weather seed (experiments: 42)")
  p.add_argument("--range", type=float, default=50.0, help="Plot half-width (m)")
  p.add_argument("--gate-transpose", action="store_true",
                 help="Transpose the gate map if it looks rotated against the points")
  p.add_argument("--out", default="work_dirs/weather_viz/predictions")
  return p.parse_args()


def make_config(out_dir, ann_file, gate):
  cmd = [sys.executable, str(HERE / "make_weather_config.py"),
         "--output-dir", str(out_dir), "--ann-file", ann_file,
         "--weather", "clean", "--severity", "0", "--modality", "both",
         "--seed", "42", "--mode", "full", "--skip-bev-map"]
  if gate:
    cmd += ["--gate", "spatial", "--gate-hidden", "64"]
  subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, stdout=subprocess.DEVNULL)
  return out_dir / "config.py"


def load_model(cfg, ckpt):
  if not Path(ckpt).exists():
    raise SystemExit(f"Checkpoint not found: {ckpt}")
  m = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
  if cfg.get("fp16", None) is not None:
    wrap_fp16_model(m)
  load_checkpoint(m, str(ckpt), map_location="cpu")
  return MMDataParallel(m.cuda(), device_ids=[0]).eval()


def set_weather(cfg, weather, sev, seed):
  cfg = copy.deepcopy(cfg)
  for op in cfg.data.test.pipeline:
    if op.get("type") == "WeatherDegradation":
      op["weather"], op["severity"], op["seed"] = weather, float(sev), seed
      op["modality"] = "both"
      op.pop("debug_dir", None)
      return cfg
  raise SystemExit("No WeatherDegradation step in data.test.pipeline")


def unwrap(x):
  while hasattr(x, "data") and not torch.is_tensor(x):
    x = x.data
  while isinstance(x, (list, tuple)):
    x = x[0]
  return x


def run_one(model, cfg, index, gate_maps):
  ds = build_dataset(cfg.data.test)
  loader = build_dataloader(Subset(ds, [index]), samples_per_gpu=1, workers_per_gpu=0,
                            dist=False, shuffle=False)
  data = next(iter(loader))
  gate_maps.clear()
  with torch.no_grad():
    res = model(return_loss=False, rescale=True, **data)[0]
  pts = unwrap(data["points"])
  pts = pts.tensor if hasattr(pts, "tensor") else pts
  pts = pts[:, :3].cpu().numpy()
  boxes = res["boxes_3d"]
  return dict(
      pts=pts,
      corners=boxes.corners[:, [0, 3, 7, 4], :2].cpu().numpy(),
      centers=boxes.gravity_center[:, :2].cpu().numpy(),
      scores=res["scores_3d"].cpu().numpy(),
      labels=res["labels_3d"].cpu().numpy(),
      gate=gate_maps[0] if gate_maps else None,
  ), ds


def ground_truth(ds, index):
  ann = ds.get_ann_info(index)
  b = ann["gt_bboxes_3d"]
  return dict(corners=b.corners[:, [0, 3, 7, 4], :2].numpy(),
              centers=b.gravity_center[:, :2].numpy(),
              labels=np.asarray(ann["gt_labels_3d"]))


def match(pred, gt, thr, rng):
  """Greedy same-class centre matching within 2 m, inside the plotted range."""
  keep = pred["scores"] >= thr
  inside = lambda c: (np.abs(c[:, 0]) < rng) & (np.abs(c[:, 1]) < rng)
  g_ok = (gt["labels"] >= 0) & inside(gt["centers"])
  p_idx = [i for i in np.argsort(-pred["scores"]) if keep[i] and inside(pred["centers"][i:i + 1])[0]]
  used, hits = set(), 0
  for i in p_idx:
    d = np.linalg.norm(gt["centers"] - pred["centers"][i], axis=1)
    d[~g_ok | (gt["labels"] != pred["labels"][i])] = np.inf
    for j in list(used):
      d[j] = np.inf
    j = int(np.argmin(d)) if len(d) else -1
    if j >= 0 and d[j] < 2.0:
      used.add(j); hits += 1
  return hits, int(g_ok.sum()), len(p_idx) - hits, keep


def panel(ax, pred, gt, keep, colour, title, sub, rng, gate, transpose):
  if gate is not None:
    g = gate.T if not transpose else gate
    im = ax.imshow(g, origin="lower", extent=[-PC_RANGE, PC_RANGE, -PC_RANGE, PC_RANGE],
                   cmap="Greens", vmin=0, vmax=1.2, alpha=0.55, zorder=0)
  else:
    im = None
  sel = (np.abs(pred["pts"][:, 0]) < rng) & (np.abs(pred["pts"][:, 1]) < rng)
  ax.scatter(pred["pts"][sel, 0], pred["pts"][sel, 1], s=0.08, c=PTS, alpha=0.5, linewidths=0, zorder=1)
  for c, lab in zip(gt["corners"], gt["labels"]):
    if lab >= 0:
      ax.add_patch(Polygon(c, closed=True, fill=False, ec=GT_COL, lw=1.6, zorder=2))
  for c, k in zip(pred["corners"], keep):
    if k:
      ax.add_patch(Polygon(c, closed=True, fill=False, ec=colour, lw=1.1, ls="--", zorder=3))
  ax.plot(0, 0, marker="s", color=TEXT, ms=4, zorder=4)
  ax.set_xlim(-rng, rng); ax.set_ylim(-rng, rng); ax.set_aspect("equal")
  ax.set_xticks([]); ax.set_yticks([])
  for s in ax.spines.values(): s.set_color("#d8d8d3")
  ax.set_title(title, fontsize=11.5, color=TEXT, loc="left", weight="bold")
  ax.text(0.02, 0.02, sub, transform=ax.transAxes, fontsize=9.5, color=TEXT, zorder=5,
          bbox=dict(fc="white", ec="none", alpha=0.85, pad=2.5))
  return im


def main():
  args = parse_args()
  out = REPO_ROOT / args.out
  out.mkdir(parents=True, exist_ok=True)
  conds = [(c.split(":")[0], float(c.split(":")[1])) for c in args.conditions]

  results = {}
  for name, ckpt, gate in (("released", args.baseline_ckpt, False), ("gated", args.gated_ckpt, True)):
    cfg_path = make_config(out / f"cfg_{name}", args.ann_file, gate)
    cfg = Config.fromfile(str(cfg_path))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    model = load_model(cfg, REPO_ROOT / ckpt)
    gate_maps = []
    fuser = getattr(model.module, "fuser", None)
    if gate and fuser is not None and hasattr(fuser, "gate"):
      fuser.gate.register_forward_hook(
          lambda m, i, o: gate_maps.append(
              (2.0 * torch.sigmoid(o.float()))[0, 0].cpu().numpy()))
    for w, s in conds:
      r, ds = run_one(model, set_weather(cfg, w, s, args.seed), args.index, gate_maps)
      results[(name, w, s)] = r
      print(f"{name:8s} {w:5s} s={s:.1f}: {int((r['scores'] >= args.score_thr).sum())} boxes"
            + (f", mean w_cam {r['gate'].mean():.3f}" if r["gate"] is not None else ""))
    del model
    torch.cuda.empty_cache()
  gt = ground_truth(ds, args.index)

  plt.rcParams.update({"figure.facecolor": BG, "font.family": "DejaVu Sans"})
  summary = {}

  def draw_row(axes, w, s):
    label = "clean" if w == "clean" else f"{w} {s:g}"
    im = None
    for ax, (name, colour) in zip(axes, (("released", BASE_COL), ("gated", GATE_COL))):
      r = results[(name, w, s)]
      hits, total, extra, keep = match(r, gt, args.score_thr, args.range)
      sub = f"found {hits} of {total} objects, {extra} extra"
      if r["gate"] is not None:
        sub += f" | mean w_cam {r['gate'].mean():.2f}"
      title = f"{'Released BEVFusion' if name == 'released' else 'Gated model'}: {label}"
      im = panel(ax, r, gt, keep, colour, title, sub, args.range, r["gate"], args.gate_transpose) or im
      summary[f"{name}_{label}"] = dict(found=hits, total=total, extra=extra,
                                        mean_w_cam=None if r["gate"] is None else float(r["gate"].mean()))
    return im

  legend = ("green = ground truth   blue dashed = released model   teal dashed = gated model   "
            f"(score >= {args.score_thr})   green shading = gate camera weight")

  # All conditions in one figure
  fig, axes = plt.subplots(len(conds), 2, figsize=(10, 5 * len(conds) + 0.6), squeeze=False)
  im = None
  for row, (w, s) in zip(axes, conds):
    im = draw_row(row, w, s) or im
  fig.suptitle(legend, fontsize=9.5, color=TEXT2, y=0.995)
  fig.tight_layout(rect=(0, 0, 1, 0.985))
  fig.savefig(out / "bev_predictions.png", dpi=160, facecolor=BG); plt.close(fig)

  # One slide-sized figure per condition
  for w, s in conds:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    im = draw_row(axes, w, s)
    if im is not None:
      cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
      cb.set_label("gate camera weight w_cam", color=TEXT2)
    fig.text(0.01, 0.01, legend, fontsize=9, color=TEXT2)
    tag = "clean" if w == "clean" else f"{w}_{int(s * 100):03d}"
    fig.savefig(out / f"bev_{tag}.png", dpi=170, facecolor=BG, bbox_inches="tight"); plt.close(fig)

  (out / "predictions.json").write_text(json.dumps(dict(index=args.index, score_thr=args.score_thr,
                                                        panels=summary), indent=2))
  for k, v in summary.items():
    print(f"  {k:22s} found {v['found']}/{v['total']}, extra {v['extra']}")
  print(f"Wrote {out}/bev_predictions.png and bev_<condition>.png")


if __name__ == "__main__":
  main()
