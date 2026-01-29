#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
tests/sensitivity_1factor_v44.py

Single-factor sensitivity for v44 weakform CNO (aligned with eval_cno_v44_weakform.py).

Outputs:
  runs/<run>/analysis/sensitivity_<factor>_<split>.csv
  runs/<run>/analysis/sensitivity_<factor>_<split>.png
"""

import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

import eval_cno_v44_weakform as ev
import train_cno_v44_weakform as tr


def resolve_ckpt_and_norm(run_dir: str, ckpt: str, norm_json: str):
    if not norm_json:
        norm_json = os.path.join(run_dir, "norm.json")
    if ckpt.lower() in ["best", "best.pt"]:
        ckpt_path = os.path.join(run_dir, "best.pt")
    elif ckpt.lower() in ["last", "last.pt"]:
        ckpt_path = os.path.join(run_dir, "last.pt")
    else:
        ckpt_path = ckpt
    return ckpt_path, norm_json


def apply_factor(batch, factor: str, scale: float):
    # clone tensors so original batch not polluted
    b2 = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            b2[k] = v.clone()
        else:
            b2[k] = v

    if factor == "EI":
        b2["scalars"][:, 1] = b2["scalars"][:, 1] * scale
        b2["scalars"][:, 2] = b2["scalars"][:, 2] * scale
    elif factor == "s_comp":
        b2["theta"][:, 1] = b2["theta"][:, 1] * scale
    elif factor == "s_q":
        b2["theta"][:, 0] = b2["theta"][:, 0] * scale
    elif factor == "K0":
        b2["in_prof"][:, 3, :] = b2["in_prof"][:, 3, :] * scale
    else:
        raise ValueError(f"Unknown factor: {factor}")

    return b2


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_glob", type=str, required=True)
    ap.add_argument("--split_npz", type=str, required=True)
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--ckpt", type=str, default="best")
    ap.add_argument("--norm_json", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_samples", type=int, default=4000, help="subsample N samples for sensitivity")
    ap.add_argument("--factor", type=str, required=True, choices=["EI", "s_comp", "s_q", "K0"])
    ap.add_argument("--scales", type=float, nargs="+", required=True, help="e.g. 0.5 1 2 4")
    ap.add_argument("--max_batches", type=int, default=0)
    args = ap.parse_args()

    run_dir = args.run
    ckpt_path, norm_json = resolve_ckpt_and_norm(run_dir, args.ckpt, args.norm_json)

    shard_paths = ev.parse_multi_glob(args.data_glob)
    if not shard_paths:
        raise FileNotFoundError(f"No shards matched: {args.data_glob}")

    split = ev.load_split(args.split_npz)
    key = f"{args.split}_global"
    if key not in split:
        raise KeyError(f"split npz missing key: {key}")

    idx = split[key]
    if args.max_samples and idx.shape[0] > args.max_samples:
        rs = np.random.RandomState(123)
        idx = rs.choice(idx, size=args.max_samples, replace=False)

    with open(norm_json, "r", encoding="utf-8") as f:
        nd = json.load(f)
    xnorm = tr.ChannelMinMax.from_json(nd["xnorm"])
    ynorm = tr.ChannelMinMax.from_json(nd["ynorm"])

    ckpt = ev.load_ckpt(ckpt_path)
    model = ev.build_model_from_ckpt(ckpt)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model.to(device).eval()

    ds = ev.V44H5Dataset(shard_paths, idx)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        collate_fn=ev.collate_fn
    )

    rows = []
    for scale in args.scales:
        wmax_list = []
        nsabs_list = []
        deltamean_list = []

        nb = 0
        for batch in loader:
            nb += 1
            if args.max_batches and nb > args.max_batches:
                break

            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            b2 = apply_factor(batch, args.factor, scale)

            xin = tr.build_input_channels(b2)
            y_pred = ynorm.decode(model(xnorm.encode(xin)))  # (B,6,nz)

            wl = y_pred[:, 0, :]
            wr = y_pred[:, 1, :]

            # max |w|
            wmax = torch.max(torch.abs(torch.cat([wl, wr], dim=1)), dim=1)[0]  # (B,)
            wmax_list.append(wmax.detach().cpu().numpy())

            # support delta / Ns (derived, same as eval)
            zgrid = b2["x"][0]
            depths = b2["depths"]
            mask_sup = b2["mask_sup"]
            comp_si_nom = b2["comp_si"]
            theta = b2["theta"]

            wl_s = ev.interp1d_linear(zgrid, wl, depths)
            wr_s = ev.interp1d_linear(zgrid, wr, depths)
            delta_p = (wr_s - wl_s)  # mm

            s_comp = theta[:, 1].view(-1, 1)
            comp_si_eff = comp_si_nom * s_comp  # m/N
            Ns_pred_MN = ((delta_p / 1000.0) / (comp_si_eff + 1e-30)) / 1e6  # MN

            ns_abs = torch.abs(Ns_pred_MN) * mask_sup
            denom = torch.sum(mask_sup, dim=1).clamp_min(1.0)
            ns_abs_mean = torch.sum(ns_abs, dim=1) / denom
            delta_abs_mean = torch.sum(torch.abs(delta_p) * mask_sup, dim=1) / denom

            nsabs_list.append(ns_abs_mean.detach().cpu().numpy())
            deltamean_list.append(delta_abs_mean.detach().cpu().numpy())

        def cat(x):
            return np.concatenate(x, axis=0) if x else np.array([], dtype=np.float32)

        wmax_all = cat(wmax_list)
        nsabs_all = cat(nsabs_list)
        dlt_all = cat(deltamean_list)

        def q(a, p):
            return float(np.quantile(a, p)) if a.size else float("nan")

        rows.append({
            "factor": args.factor,
            "scale": float(scale),
            "wmax_mm_mean": float(np.mean(wmax_all)) if wmax_all.size else float("nan"),
            "wmax_mm_p50": q(wmax_all, 0.50),
            "wmax_mm_p90": q(wmax_all, 0.90),
            "Ns_abs_MN_mean": float(np.mean(nsabs_all)) if nsabs_all.size else float("nan"),
            "delta_abs_mm_mean": float(np.mean(dlt_all)) if dlt_all.size else float("nan"),
        })

    ana_dir = os.path.join(run_dir, "analysis")
    os.makedirs(ana_dir, exist_ok=True)

    csv_path = os.path.join(ana_dir, f"sensitivity_{args.factor}_{args.split}.csv")
    # write CSV (no pandas dependency required)
    import csv
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # plot
    scales = [r["scale"] for r in rows]
    wmean = [r["wmax_mm_mean"] for r in rows]
    nsmean = [r["Ns_abs_MN_mean"] for r in rows]

    fig_path = os.path.join(ana_dir, f"sensitivity_{args.factor}_{args.split}.pdf")
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(scales, wmean, marker="o")
    plt.xlabel(f"{args.factor} scale")
    plt.ylabel("mean max|w| (mm)")
    plt.title("Displacement sensitivity")

    plt.subplot(1, 2, 2)
    plt.plot(scales, nsmean, marker="o")
    plt.xlabel(f"{args.factor} scale")
    plt.ylabel("mean |Ns_pred| (MN)")
    plt.title("Support force sensitivity")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print(f"[OK] saved: {csv_path}")
    print(f"[OK] saved: {fig_path}")


if __name__ == "__main__":
    main()

