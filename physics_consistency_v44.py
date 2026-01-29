#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
tests/physics_consistency_v44.py

Physics consistency checks for v44 weakform CNO (aligned with eval_cno_v44_weakform.py).

Outputs:
  runs/<run>/analysis/physics_consistency_<split>.json
  runs/<run>/analysis/physics_consistency_<split>.png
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


def grad1_x(y: torch.Tensor, dx: float) -> torch.Tensor:
    # y: (B,nz) derivative w.r.t. x in [0,1]
    return torch.gradient(y, spacing=(dx,), dim=1)[0]


def grad2_x(y: torch.Tensor, dx: float) -> torch.Tensor:
    return grad1_x(grad1_x(y, dx), dx)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_glob", type=str, required=True,
                    help='H5 shards glob, e.g. "data_retaining/*.h5" or "a/*.h5,b/*.h5"')
    ap.add_argument("--split_npz", type=str, required=True,
                    help="split npz, must contain <split>_global")
    ap.add_argument("--run", type=str, required=True,
                    help="runs/<name> directory (contains best.pt, norm.json)")
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--ckpt", type=str, default="best", help='"best" | "last" | path/to/pt')
    ap.add_argument("--norm_json", type=str, default="", help="override norm.json path")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_samples", type=int, default=0, help="if >0 subsample N samples from split")
    ap.add_argument("--max_batches", type=int, default=0, help="if >0 stop after N batches")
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

    # accumulators
    Mcurv_L = []
    Mcurv_R = []
    Vmom_L = []
    Vmom_R = []
    compat_abs = []

    nb = 0
    for batch in loader:
        nb += 1
        if args.max_batches and nb > args.max_batches:
            break

        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(device)

        xin = tr.build_input_channels(batch)
        y_pred = ynorm.decode(model(xnorm.encode(xin)))  # (B,6,nz), physical

        wl_mm = y_pred[:, 0, :]
        wr_mm = y_pred[:, 1, :]
        Ml_MNm = y_pred[:, 2, :]
        Mr_MNm = y_pred[:, 3, :]
        Vl_MN = y_pred[:, 4, :]
        Vr_MN = y_pred[:, 5, :]

        # x in [0,1]
        xgrid = batch["x"]  # (B,nz) but typically identical across B
        x0 = xgrid[0]
        nz = x0.numel()
        dx = float((x0[-1] - x0[0]).item() / max(nz - 1, 1))

        L_m = batch["scalars"][:, 0].view(-1, 1)  # (B,1)
        EI_l_nom = batch["scalars"][:, 1]
        EI_r_nom = batch["scalars"][:, 2]
        theta = batch["theta"]
        s_EI = theta[:, 2]
        EI_l_eff = (EI_l_nom * s_EI).view(-1, 1)  # (B,1)
        EI_r_eff = (EI_r_nom * s_EI).view(-1, 1)

        # --- (1) M ~ -EI * d2w/dz2 ---
        wl_m = wl_mm * 1e-3
        wr_m = wr_mm * 1e-3

        d2wl_dx2 = grad2_x(wl_m, dx)
        d2wr_dx2 = grad2_x(wr_m, dx)

        d2wl_dz2 = d2wl_dx2 / (L_m * L_m + 1e-30)
        d2wr_dz2 = d2wr_dx2 / (L_m * L_m + 1e-30)

        Ml_from_w_Nm = -EI_l_eff * d2wl_dz2
        Mr_from_w_Nm = -EI_r_eff * d2wr_dz2

        Ml_pred_Nm = Ml_MNm * 1e6
        Mr_pred_Nm = Mr_MNm * 1e6

        MresL = torch.sqrt(torch.mean((Ml_pred_Nm - Ml_from_w_Nm) ** 2, dim=1))
        MresR = torch.sqrt(torch.mean((Mr_pred_Nm - Mr_from_w_Nm) ** 2, dim=1))

        Mcurv_L.append(MresL.detach().cpu().numpy())
        Mcurv_R.append(MresR.detach().cpu().numpy())

        # --- (2) V ~ dM/dz ---
        dMl_dx = grad1_x(Ml_pred_Nm, dx)
        dMr_dx = grad1_x(Mr_pred_Nm, dx)

        dMl_dz = dMl_dx / (L_m + 1e-30)
        dMr_dz = dMr_dx / (L_m + 1e-30)

        Vl_pred_N = Vl_MN * 1e6
        Vr_pred_N = Vr_MN * 1e6

        VresL = torch.sqrt(torch.mean((Vl_pred_N - dMl_dz) ** 2, dim=1))
        VresR = torch.sqrt(torch.mean((Vr_pred_N - dMr_dz) ** 2, dim=1))

        Vmom_L.append(VresL.detach().cpu().numpy())
        Vmom_R.append(VresR.detach().cpu().numpy())

        # --- (3) compat diagnostic: same as eval_cno_v44_weakform.py ---
        zgrid = batch["x"][0]  # (nz,)
        depths = batch["depths"]          # (B,S) (must match x coordinate as in eval)
        comp_si_nom = batch["comp_si"]    # (B,S)
        mask_sup = batch["mask_sup"]      # (B,S)
        Ns_true = batch["Ns"]             # (B,S) MN

        wl_p_s = ev.interp1d_linear(zgrid, wl_mm, depths)
        wr_p_s = ev.interp1d_linear(zgrid, wr_mm, depths)
        delta_p = (wr_p_s - wl_p_s)  # mm

        s_comp = theta[:, 1].view(-1, 1)
        comp_si_eff = comp_si_nom * s_comp  # (B,S) m/N

        compat_mm = delta_p - (comp_si_eff * (Ns_true * 1e6)) * 1000.0  # mm
        compat_abs_batch = (torch.abs(compat_mm) * mask_sup)
        compat_abs.append(compat_abs_batch[mask_sup > 0.5].detach().cpu().numpy())

    # concat
    def cat(xs):
        if not xs:
            return np.array([], dtype=np.float32)
        return np.concatenate(xs, axis=0)

    Mcurv_L = cat(Mcurv_L)
    Mcurv_R = cat(Mcurv_R)
    Vmom_L = cat(Vmom_L)
    Vmom_R = cat(Vmom_R)
    compat_abs = cat(compat_abs)

    def stats(a):
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {"mean": float("nan"), "p50": float("nan"), "p90": float("nan"), "p99": float("nan"), "max": float("nan")}
        return {
            "mean": float(np.mean(a)),
            "p50": float(np.quantile(a, 0.50)),
            "p90": float(np.quantile(a, 0.90)),
            "p99": float(np.quantile(a, 0.99)),
            "max": float(np.max(a)),
        }

    out = {
        "run": run_dir,
        "ckpt": ckpt_path,
        "split": args.split,
        "M_vs_curvature_RMSE_Nm": {"left": stats(Mcurv_L), "right": stats(Mcurv_R)},
        "V_vs_dMdz_RMSE_N": {"left": stats(Vmom_L), "right": stats(Vmom_R)},
        "compat_abs_mm": stats(compat_abs),
    }

    ana_dir = os.path.join(run_dir, "analysis")
    os.makedirs(ana_dir, exist_ok=True)
    json_path = os.path.join(ana_dir, f"physics_consistency_{args.split}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # plot
    fig_path = os.path.join(ana_dir, f"physics_consistency_{args.split}.pdf")
    plt.figure(figsize=(10, 6))
    bins = 60

    plt.subplot(2, 3, 1); plt.hist(Mcurv_L[np.isfinite(Mcurv_L)], bins=bins); plt.title("M~-EI w'' (L) RMSE [N·m]")
    plt.subplot(2, 3, 2); plt.hist(Mcurv_R[np.isfinite(Mcurv_R)], bins=bins); plt.title("M~-EI w'' (R) RMSE [N·m]")
    plt.subplot(2, 3, 3); plt.hist(compat_abs[np.isfinite(compat_abs)], bins=bins); plt.title("compat |Δ-comp·Ns| [mm]")

    plt.subplot(2, 3, 4); plt.hist(Vmom_L[np.isfinite(Vmom_L)], bins=bins); plt.title("V~dM/dz (L) RMSE [N]")
    plt.subplot(2, 3, 5); plt.hist(Vmom_R[np.isfinite(Vmom_R)], bins=bins); plt.title("V~dM/dz (R) RMSE [N]")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print(f"[OK] saved: {json_path}")
    print(f"[OK] saved: {fig_path}")


if __name__ == "__main__":
    main()

