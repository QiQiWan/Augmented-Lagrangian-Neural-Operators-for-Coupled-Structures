#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
One-click runner for v44 analyses:
  (1) Physics consistency check
  (2) Single-factor sensitivity
  (3) Connector (support) saliency

All outputs are centralized into ONE folder:
  <out_root>/
      by_run/<run_name>/...
      summary/physics_<split>.csv
      summary/sensitivity_<factor>_<split>.csv
      summary/index.json

Assumes you run from repo root so that:
  import train_cno_v44_weakform as tr
  import eval_cno_v44_weakform as ev
works.
"""

import os
import re
import json
import csv
import glob
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
# import matplotlib.pyplot as plt

import eval_cno_v44_weakform as ev
import train_cno_v44_weakform as tr

def get_plt():
    # IMPORTANT: must be called before importing pyplot
    import os
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    return plt

# -----------------------------
# utilities
# -----------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def now_tag():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_csv_list(s: str) -> List[str]:
    # allow comma or semicolon separated
    parts = []
    for x in re.split(r"[;,]", s.strip()):
        x = x.strip()
        if x:
            parts.append(x)
    return parts


def list_run_dirs(runs_root: str, patterns: List[str]) -> List[str]:
    out = []
    for pat in patterns:
        out.extend(glob.glob(os.path.join(runs_root, pat)))
    out = [p for p in out if os.path.isdir(p)]
    out = sorted(set(out))

    # skip report folders / hidden
    out2 = []
    for p in out:
        name = os.path.basename(p)
        if name.startswith("_"):
            continue
        # require weights + norm
        if not (os.path.exists(os.path.join(p, "best.pt")) and os.path.exists(os.path.join(p, "norm.json"))):
            continue
        out2.append(p)
    return out2


def detect_domain(run_name: str) -> str:
    if run_name.startswith("industrial"):
        return "industrial"
    if run_name.startswith("retaining") or run_name.startswith("围护"):
        return "retaining"
    # default: treat as unknown
    return "unknown"


def resolve_ckpt_path(run_dir: str, ckpt_choice: str) -> str:
    c = ckpt_choice.lower()
    if c in ["best", "best.pt"]:
        return os.path.join(run_dir, "best.pt")
    if c in ["last", "last.pt"]:
        return os.path.join(run_dir, "last.pt")
    return ckpt_choice


def load_norms(norm_json: str):
    with open(norm_json, "r", encoding="utf-8") as f:
        nd = json.load(f)
    xnorm = tr.ChannelMinMax.from_json(nd["xnorm"])
    ynorm = tr.ChannelMinMax.from_json(nd["ynorm"])
    return xnorm, ynorm


def _extract_state_dict(ckpt):
    # 兼容常见保存格式
    if isinstance(ckpt, dict):
        for k in ("model", "state_dict", "net", "ema"):
            v = ckpt.get(k, None)
            if isinstance(v, dict) and v:
                return v
    return ckpt  # 有些 pt 直接就是 state_dict


def _canonicalize_state_dict(sd: dict) -> dict:
    if not isinstance(sd, dict):
        return sd

    # 1) strip DDP module.
    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}

    # 2) strip common prefix up to stem.weight (e.g. "backbone.", "model.", etc.)
    stem_key = next((k for k in sd.keys() if k.endswith("stem.weight")), None)
    if stem_key is not None and stem_key != "stem.weight":
        prefix = stem_key[: -len("stem.weight")]
        # 只保留同前缀的参数，避免把 optimizer/其他杂项混进来
        prefixed = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if "stem.weight" in prefixed:
            sd = prefixed

    return sd


def load_model(run_dir: str, ckpt_choice: str, device: torch.device):
    ckpt_path = resolve_ckpt_path(run_dir, ckpt_choice)
    ckpt = ev.load_ckpt(ckpt_path)

    sd = _extract_state_dict(ckpt)
    sd = _canonicalize_state_dict(sd)

    # 关键：这里传入的是“已规范化的 state_dict”，保证包含 stem.weight
    model = ev.build_model_from_ckpt(sd)
    model.load_state_dict(sd, strict=True)

    model.to(device).eval()
    return model, ckpt_path


def subsample_idx(idx: np.ndarray, max_samples: int, seed: int = 123) -> np.ndarray:
    if max_samples <= 0 or idx.shape[0] <= max_samples:
        return idx
    rs = np.random.RandomState(seed)
    return rs.choice(idx, size=max_samples, replace=False)


def grad1_x(y: torch.Tensor, dx: float) -> torch.Tensor:
    return torch.gradient(y, spacing=(dx,), dim=1)[0]


def grad2_x(y: torch.Tensor, dx: float) -> torch.Tensor:
    return grad1_x(grad1_x(y, dx), dx)


def masked_mean(x: torch.Tensor, m: torch.Tensor, eps: float = 1e-6):
    return (x * m).sum() / (m.sum() + eps)


# -----------------------------
# (1) Physics consistency
# -----------------------------
@torch.no_grad()
def run_physics_consistency(
    run_dir: str,
    out_dir: str,
    data_glob: str,
    split_npz: str,
    split_name: str,
    ckpt_choice: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_samples: int,
    max_batches: int,
):
    run_name = os.path.basename(run_dir)
    ensure_dir(out_dir)

    # load norms + model
    norm_json = os.path.join(run_dir, "norm.json")
    xnorm, ynorm = load_norms(norm_json)
    model, ckpt_path = load_model(run_dir, ckpt_choice, device)

    shard_paths = ev.parse_multi_glob(data_glob)
    split = ev.load_split(split_npz)
    idx = split[f"{split_name}_global"]
    idx = subsample_idx(idx, max_samples)

    ds = ev.V44H5Dataset(shard_paths, idx)
    mp_ctx = "spawn" if num_workers and num_workers > 0 else None

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        multiprocessing_context=mp_ctx,   # <- 新增
        pin_memory=(device.type == "cuda"),
        collate_fn=ev.collate_fn,
        drop_last=False,
    )
    
    Mcurv_L, Mcurv_R = [], []
    Vmom_L, Vmom_R = [], []
    compat_abs = []

    for bi, batch in enumerate(loader):
        if max_batches > 0 and bi >= max_batches:
            break

        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        # forward
        xin = tr.build_input_channels(batch)
        y_pred = ynorm.decode(model(xnorm.encode(xin))).float()  # (B,6,nz)

        wl_mm = y_pred[:, 0, :]
        wr_mm = y_pred[:, 1, :]
        Ml_MNm = y_pred[:, 2, :]
        Mr_MNm = y_pred[:, 3, :]
        Vl_MN = y_pred[:, 4, :]
        Vr_MN = y_pred[:, 5, :]

        # x-grid in [0,1]
        xgrid = batch["x"]
        x0 = xgrid[0]
        nz = x0.numel()
        dx = float((x0[-1] - x0[0]).item() / max(nz - 1, 1))

        # scalars: [Lmax, EI_l, EI_r]
        L_m = batch["scalars"][:, 0].view(-1, 1)
        EI_l_nom = batch["scalars"][:, 1]
        EI_r_nom = batch["scalars"][:, 2]
        theta = batch["theta"]
        s_EI = theta[:, 2]
        EI_l_eff = (EI_l_nom * s_EI).view(-1, 1)
        EI_r_eff = (EI_r_nom * s_EI).view(-1, 1)

        # M ~ -EI w'' (convert w: mm->m, and x->z scaling)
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

        # V ~ dM/dz (x->z scaling)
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

        # compat diagnostic (aligned with eval)
        zgrid = batch["x"][0]         # (nz,)
        depths = batch["depths"]      # (B,S)
        comp_si_nom = batch["comp_si"]
        mask_sup = batch["mask_sup"]
        Ns_true = batch["Ns"]         # (B,S) MN

        wl_s = ev.interp1d_linear(zgrid, wl_mm, depths)
        wr_s = ev.interp1d_linear(zgrid, wr_mm, depths)
        delta_p = (wr_s - wl_s)  # mm

        s_comp = theta[:, 1].view(-1, 1)
        comp_si_eff = comp_si_nom * s_comp  # m/N

        compat_mm = delta_p - (comp_si_eff * (Ns_true * 1e6)) * 1000.0
        compat_abs_batch = (torch.abs(compat_mm) * mask_sup)
        compat_abs.append(compat_abs_batch[mask_sup > 0.5].detach().cpu().numpy())

    ds.close()

    def cat(xs):
        return np.concatenate(xs, axis=0) if xs else np.array([], dtype=np.float32)

    Mcurv_L = cat(Mcurv_L)
    Mcurv_R = cat(Mcurv_R)
    Vmom_L = cat(Vmom_L)
    Vmom_R = cat(Vmom_R)
    compat_abs = cat(compat_abs)

    def stats(a):
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {"mean": np.nan, "p50": np.nan, "p90": np.nan, "p99": np.nan, "max": np.nan}
        return {
            "mean": float(np.mean(a)),
            "p50": float(np.quantile(a, 0.50)),
            "p90": float(np.quantile(a, 0.90)),
            "p99": float(np.quantile(a, 0.99)),
            "max": float(np.max(a)),
        }

    out = {
        "run": run_name,
        "run_dir": run_dir,
        "ckpt": ckpt_path,
        "split": split_name,
        "M_vs_curvature_RMSE_Nm_left": stats(Mcurv_L),
        "M_vs_curvature_RMSE_Nm_right": stats(Mcurv_R),
        "V_vs_dMdz_RMSE_N_left": stats(Vmom_L),
        "V_vs_dMdz_RMSE_N_right": stats(Vmom_R),
        "compat_abs_mm": stats(compat_abs),
    }

    json_path = os.path.join(out_dir, f"physics_consistency_{split_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    png_path = os.path.join(out_dir, f"physics_consistency_{split_name}.pdf")
    plt = get_plt()
    plt.figure(figsize=(10, 6))
    bins = 60
    plt.subplot(2, 3, 1); plt.hist(Mcurv_L[np.isfinite(Mcurv_L)], bins=bins); plt.title("M~-EI w'' (L) RMSE [N·m]")
    plt.subplot(2, 3, 2); plt.hist(Mcurv_R[np.isfinite(Mcurv_R)], bins=bins); plt.title("M~-EI w'' (R) RMSE [N·m]")
    plt.subplot(2, 3, 3); plt.hist(compat_abs[np.isfinite(compat_abs)], bins=bins); plt.title("compat |Δ-comp·Ns| [mm]")
    plt.subplot(2, 3, 4); plt.hist(Vmom_L[np.isfinite(Vmom_L)], bins=bins); plt.title("V~dM/dz (L) RMSE [N]")
    plt.subplot(2, 3, 5); plt.hist(Vmom_R[np.isfinite(Vmom_R)], bins=bins); plt.title("V~dM/dz (R) RMSE [N]")
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()

    return out, json_path, png_path


# -----------------------------
# (2) Sensitivity
# -----------------------------
def apply_factor(batch: Dict[str, Any], factor: str, scale: float) -> Dict[str, Any]:
    b2 = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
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
def run_sensitivity(
    run_dir: str,
    out_dir: str,
    data_glob: str,
    split_npz: str,
    split_name: str,
    ckpt_choice: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_samples: int,
    max_batches: int,
    factor: str,
    scales: List[float],
):
    run_name = os.path.basename(run_dir)
    ensure_dir(out_dir)

    norm_json = os.path.join(run_dir, "norm.json")
    xnorm, ynorm = load_norms(norm_json)
    model, ckpt_path = load_model(run_dir, ckpt_choice, device)

    shard_paths = ev.parse_multi_glob(data_glob)
    split = ev.load_split(split_npz)
    idx = split[f"{split_name}_global"]
    idx = subsample_idx(idx, max_samples)

    ds = ev.V44H5Dataset(shard_paths, idx)
    mp_ctx = "spawn" if num_workers and num_workers > 0 else None

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        multiprocessing_context=mp_ctx,   # <- 新增
        pin_memory=(device.type == "cuda"),
        collate_fn=ev.collate_fn,
        drop_last=False,
    )

    rows = []
    for scale in scales:
        wmax_list, nsabs_list, deltamean_list = [], [], []

        for bi, batch in enumerate(loader):
            if max_batches > 0 and bi >= max_batches:
                break

            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)

            b2 = apply_factor(batch, factor, scale)

            xin = tr.build_input_channels(b2)
            y_pred = ynorm.decode(model(xnorm.encode(xin))).float()  # (B,6,nz)

            wl = y_pred[:, 0, :]
            wr = y_pred[:, 1, :]

            wmax = torch.max(torch.abs(torch.cat([wl, wr], dim=1)), dim=1)[0]
            wmax_list.append(wmax.detach().cpu().numpy())

            # derived Ns (aligned with eval)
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

            Ns_pred_MN = ((delta_p / 1000.0) / (comp_si_eff + 1e-30)) / 1e6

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
            "run": run_name,
            "split": split_name,
            "factor": factor,
            "scale": float(scale),
            "wmax_mm_mean": float(np.mean(wmax_all)) if wmax_all.size else float("nan"),
            "wmax_mm_p50": q(wmax_all, 0.50),
            "wmax_mm_p90": q(wmax_all, 0.90),
            "Ns_abs_MN_mean": float(np.mean(nsabs_all)) if nsabs_all.size else float("nan"),
            "delta_abs_mm_mean": float(np.mean(dlt_all)) if dlt_all.size else float("nan"),
            "ckpt": ckpt_path,
        })

    ds.close()

    csv_path = os.path.join(out_dir, f"sensitivity_{factor}_{split_name}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    png_path = os.path.join(out_dir, f"sensitivity_{factor}_{split_name}.pdf")
    xs = [r["scale"] for r in rows]
    y1 = [r["wmax_mm_mean"] for r in rows]
    y2 = [r["Ns_abs_MN_mean"] for r in rows]
    plt = get_plt()
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(xs, y1, marker="o")
    plt.xlabel(f"{factor} scale")
    plt.ylabel("mean max|w| (mm)")
    plt.title("Displacement sensitivity")

    plt.subplot(1, 2, 2)
    plt.plot(xs, y2, marker="o")
    plt.xlabel(f"{factor} scale")
    plt.ylabel("mean |Ns_pred| (MN)")
    plt.title("Support force sensitivity")

    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()

    return rows, csv_path, png_path


# -----------------------------
# (3) Connector saliency
# -----------------------------
@torch.enable_grad()
def run_connector_saliency(
    run_dir: str,
    out_dir: str,
    data_glob: str,
    split_npz: str,
    split_name: str,
    ckpt_choice: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_samples: int,
    n_batches: int,
    objective: str,
    sid: int,
):
    run_name = os.path.basename(run_dir)
    ensure_dir(out_dir)

    norm_json = os.path.join(run_dir, "norm.json")
    xnorm, ynorm = load_norms(norm_json)
    model, ckpt_path = load_model(run_dir, ckpt_choice, device)

    shard_paths = ev.parse_multi_glob(data_glob)
    split = ev.load_split(split_npz)
    idx = split[f"{split_name}_global"]
    idx = subsample_idx(idx, max_samples)

    ds = ev.V44H5Dataset(shard_paths, idx)
    mp_ctx = "spawn" if num_workers and num_workers > 0 else None

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        multiprocessing_context=mp_ctx,   # <- 新增
        pin_memory=(device.type == "cuda"),
        collate_fn=ev.collate_fn,
        drop_last=False,
    )

    sal_sum = None
    used = 0

    for bi, batch in enumerate(loader):
        if bi >= n_batches:
            break

        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        xin = tr.build_input_channels(batch)
        xin.requires_grad_(True)

        # forward (need grad)
        y_pred = ynorm.decode(model(xnorm.encode(xin))).float()
        wl_mm = y_pred[:, 0, :]
        wr_mm = y_pred[:, 1, :]

        # derived Ns (aligned with eval)
        zgrid = batch["x"][0]
        depths = batch["depths"]
        mask_sup = batch["mask_sup"]
        comp_si_nom = batch["comp_si"]
        theta = batch["theta"]

        wl_s = ev.interp1d_linear(zgrid, wl_mm, depths)
        wr_s = ev.interp1d_linear(zgrid, wr_mm, depths)
        delta_p = (wr_s - wl_s)  # mm

        s_comp = theta[:, 1].view(-1, 1)
        comp_si_eff = comp_si_nom * s_comp  # m/N
        Ns_pred_MN = ((delta_p / 1000.0) / (comp_si_eff + 1e-30)) / 1e6  # MN

        if objective == "ns_abs_mean":
            obj = masked_mean(torch.abs(Ns_pred_MN), mask_sup)
        elif objective == "ns_abs_sid":
            sid2 = int(max(0, min(sid, Ns_pred_MN.shape[1] - 1)))
            obj = masked_mean(torch.abs(Ns_pred_MN[:, sid2]), mask_sup[:, sid2])
        else:
            raise ValueError("objective must be ns_abs_mean or ns_abs_sid")

        if xin.grad is not None:
            xin.grad.zero_()
        model.zero_grad(set_to_none=True)

        obj.backward()

        sal = xin.grad.detach().abs().mean(dim=0).cpu().numpy()  # (C=17,nz)
        sal_sum = sal if sal_sum is None else (sal_sum + sal)
        used += 1

    ds.close()

    if used == 0:
        raise RuntimeError("No batches processed for saliency.")

    sal_avg = sal_sum / float(used)

    npz_path = os.path.join(out_dir, f"connector_saliency_{split_name}.npz")
    np.savez_compressed(
        npz_path,
        saliency=sal_avg,
        objective=objective,
        sid=int(sid),
        used_batches=int(used),
        ckpt=ckpt_path,
    )

    png_path = os.path.join(out_dir, f"connector_saliency_{split_name}.pdf")
    plt = get_plt()
    plt.figure(figsize=(12, 5))
    plt.imshow(sal_avg, aspect="auto")
    plt.xlabel("z grid index")
    plt.ylabel("input channel index (17)")
    plt.title(f"{run_name} saliency ({objective}) avg over {used} batches")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()

    meta = {
        "run": run_name,
        "split": split_name,
        "objective": objective,
        "sid": int(sid),
        "used_batches": int(used),
        "ckpt": ckpt_path,
        "npz": npz_path,
        "png": png_path,
    }
    meta_path = os.path.join(out_dir, f"connector_saliency_{split_name}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return meta, meta_path, png_path


# -----------------------------
# main driver
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", type=str, default="runs", help="root folder containing run directories")
    ap.add_argument("--runs_glob", type=str, default="industrial*,retaining*,围护*",
                    help='comma/semicolon separated globs relative to runs_root')
    ap.add_argument("--out_root", type=str, default="analysis_bundle", help="central output folder")
    ap.add_argument("--tag", type=str, default="", help="subfolder name inside out_root (default: timestamp)")

    # dataset mapping
    ap.add_argument("--retaining_data_glob", type=str, default="", help="H5 shards glob for retaining")
    ap.add_argument("--retaining_split_npz", type=str, default="", help="split npz for retaining")
    ap.add_argument("--industrial_data_glob", type=str, default="", help="H5 shards glob for industrial")
    ap.add_argument("--industrial_split_npz", type=str, default="", help="split npz for industrial")

    # execution
    ap.add_argument("--splits", type=str, default="test", help="comma-separated splits to run, e.g. test,val")
    ap.add_argument("--ckpt", type=str, default="best", help="best|last|path/to/pt")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    # physics
    ap.add_argument("--do_physics", action="store_true", help="run physics consistency")
    ap.add_argument("--physics_batch_size", type=int, default=256)
    ap.add_argument("--physics_num_workers", type=int, default=8)
    ap.add_argument("--physics_max_samples", type=int, default=0)
    ap.add_argument("--physics_max_batches", type=int, default=0)

    # sensitivity
    ap.add_argument("--do_sensitivity", action="store_true", help="run sensitivity")
    ap.add_argument("--sensitivity_split", type=str, default="test", help="which split to use for sensitivity")
    ap.add_argument("--sensitivity_factors", type=str, default="EI", help="comma-separated: EI,s_comp,s_q,K0")
    ap.add_argument("--sensitivity_scales", type=str, default="0.5,1,2,4", help="comma-separated floats")
    ap.add_argument("--sensitivity_batch_size", type=int, default=256)
    ap.add_argument("--sensitivity_num_workers", type=int, default=8)
    ap.add_argument("--sensitivity_max_samples", type=int, default=4000)
    ap.add_argument("--sensitivity_max_batches", type=int, default=0)

    # saliency
    ap.add_argument("--do_saliency", action="store_true", help="run connector saliency")
    ap.add_argument("--saliency_split", type=str, default="test")
    ap.add_argument("--saliency_batch_size", type=int, default=64)
    ap.add_argument("--saliency_num_workers", type=int, default=4)
    ap.add_argument("--saliency_max_samples", type=int, default=1024)
    ap.add_argument("--saliency_n_batches", type=int, default=6)
    ap.add_argument("--saliency_objective", type=str, default="ns_abs_mean", choices=["ns_abs_mean", "ns_abs_sid"])
    ap.add_argument("--saliency_sid", type=int, default=0)

    ap.add_argument("--dry_run", action="store_true", help="only list runs, do not run")
    ap.add_argument("--safe_mode", action="store_true",
                    help="force MPLBACKEND=Agg and set all num_workers=0")


    args = ap.parse_args()

    tag = args.tag.strip() or now_tag()
    out_root = os.path.join(args.out_root, tag)
    by_run_dir = os.path.join(out_root, "by_run")
    summary_dir = os.path.join(out_root, "summary")
    ensure_dir(by_run_dir)
    ensure_dir(summary_dir)

    patterns = parse_csv_list(args.runs_glob)
    run_dirs = list_run_dirs(args.runs_root, patterns)

    if not run_dirs:
        raise RuntimeError(f"No run dirs found under {args.runs_root} with patterns={patterns}")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    sens_factors = [s.strip() for s in args.sensitivity_factors.split(",") if s.strip()]
    sens_scales = [float(x.strip()) for x in args.sensitivity_scales.split(",") if x.strip()]

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    # manifest
    manifest = {
        "out_root": out_root,
        "time": tag,
        "runs_root": args.runs_root,
        "runs_glob": args.runs_glob,
        "device": str(device),
        "do_physics": bool(args.do_physics),
        "do_sensitivity": bool(args.do_sensitivity),
        "do_saliency": bool(args.do_saliency),
        "retaining_data_glob": args.retaining_data_glob,
        "retaining_split_npz": args.retaining_split_npz,
        "industrial_data_glob": args.industrial_data_glob,
        "industrial_split_npz": args.industrial_split_npz,
        "runs": [],
    }

    # summary accumulators
    physics_rows = []   # list of dicts
    sens_rows_all = []  # list of dicts (each row already contains run/factor/scale)
    sal_rows = []       # list of dicts

    print(f"[INFO] Found {len(run_dirs)} run dirs.")
    for rd in run_dirs:
        rn = os.path.basename(rd)
        dom = detect_domain(rn)

        if dom == "industrial":
            data_glob = args.industrial_data_glob
            split_npz = args.industrial_split_npz
        elif dom == "retaining":
            data_glob = args.retaining_data_glob
            split_npz = args.retaining_split_npz
        else:
            data_glob = ""
            split_npz = ""

        if not data_glob or not split_npz:
            print(f"[SKIP] {rn}: missing dataset args for domain={dom}")
            continue

        run_out_dir = os.path.join(by_run_dir, rn)
        ensure_dir(run_out_dir)

        run_entry = {"run": rn, "run_dir": rd, "domain": dom, "out_dir": run_out_dir, "results": {}}
        manifest["runs"].append(run_entry)

        if args.dry_run:
            continue
        if args.safe_mode:
            os.environ["MPLBACKEND"] = "Agg"
            args.physics_num_workers = 0
            args.sensitivity_num_workers = 0
            args.saliency_num_workers = 0

        # (1) physics
        if args.do_physics:
            for sp in splits:
                try:
                    out, jpath, ppath = run_physics_consistency(
                        rd, run_out_dir,
                        data_glob=data_glob,
                        split_npz=split_npz,
                        split_name=sp,
                        ckpt_choice=args.ckpt,
                        device=device,
                        batch_size=args.physics_batch_size,
                        num_workers=args.physics_num_workers,
                        max_samples=args.physics_max_samples,
                        max_batches=args.physics_max_batches,
                    )
                    run_entry["results"][f"physics_{sp}"] = {"json": jpath, "png": ppath}
                    # flatten summary row
                    physics_rows.append({
                        "run": rn, "domain": dom, "split": sp,
                        "compat_abs_mm_mean": out["compat_abs_mm"]["mean"],
                        "compat_abs_mm_p90": out["compat_abs_mm"]["p90"],
                        "M_RMSE_L_mean_Nm": out["M_vs_curvature_RMSE_Nm_left"]["mean"],
                        "M_RMSE_R_mean_Nm": out["M_vs_curvature_RMSE_Nm_right"]["mean"],
                        "V_RMSE_L_mean_N": out["V_vs_dMdz_RMSE_N_left"]["mean"],
                        "V_RMSE_R_mean_N": out["V_vs_dMdz_RMSE_N_right"]["mean"],
                        "ckpt": out["ckpt"],
                    })
                    print(f"[OK] physics {rn} {sp}")
                except Exception as e:
                    print(f"[ERR] physics {rn} {sp}: {e}")

        # (2) sensitivity
        if args.do_sensitivity:
            sp = args.sensitivity_split
            for fac in sens_factors:
                try:
                    rows, csv_path, png_path = run_sensitivity(
                        rd, run_out_dir,
                        data_glob=data_glob,
                        split_npz=split_npz,
                        split_name=sp,
                        ckpt_choice=args.ckpt,
                        device=device,
                        batch_size=args.sensitivity_batch_size,
                        num_workers=args.sensitivity_num_workers,
                        max_samples=args.sensitivity_max_samples,
                        max_batches=args.sensitivity_max_batches,
                        factor=fac,
                        scales=sens_scales,
                    )
                    run_entry["results"][f"sensitivity_{fac}_{sp}"] = {"csv": csv_path, "png": png_path}
                    sens_rows_all.extend(rows)
                    print(f"[OK] sensitivity {rn} {fac} {sp}")
                except Exception as e:
                    print(f"[ERR] sensitivity {rn} {fac} {sp}: {e}")

        # (3) saliency
        if args.do_saliency:
            sp = args.saliency_split
            try:
                meta, jpath, png_path = run_connector_saliency(
                    rd, run_out_dir,
                    data_glob=data_glob,
                    split_npz=split_npz,
                    split_name=sp,
                    ckpt_choice=args.ckpt,
                    device=device,
                    batch_size=args.saliency_batch_size,
                    num_workers=args.saliency_num_workers,
                    max_samples=args.saliency_max_samples,
                    n_batches=args.saliency_n_batches,
                    objective=args.saliency_objective,
                    sid=args.saliency_sid,
                )
                run_entry["results"][f"saliency_{sp}"] = {"json": jpath, "png": png_path}
                sal_rows.append({
                    "run": rn, "domain": dom, "split": sp,
                    "objective": meta["objective"],
                    "sid": meta["sid"],
                    "used_batches": meta["used_batches"],
                    "png": png_path,
                    "npz": meta["npz"],
                    "ckpt": meta["ckpt"],
                })
                print(f"[OK] saliency {rn} {sp}")
            except Exception as e:
                print(f"[ERR] saliency {rn} {sp}: {e}")

    # write manifest
    manifest_path = os.path.join(summary_dir, "index.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # write summary CSVs
    if physics_rows:
        phys_csv = os.path.join(summary_dir, "physics_summary.csv")
        with open(phys_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(physics_rows[0].keys()))
            w.writeheader()
            w.writerows(physics_rows)

    if sens_rows_all:
        # one file for all sensitivity rows
        sens_csv = os.path.join(summary_dir, "sensitivity_summary.csv")
        with open(sens_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sens_rows_all[0].keys()))
            w.writeheader()
            w.writerows(sens_rows_all)

    if sal_rows:
        sal_csv = os.path.join(summary_dir, "saliency_summary.csv")
        with open(sal_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sal_rows[0].keys()))
            w.writeheader()
            w.writerows(sal_rows)

    print(f"\n[DONE] All results written to: {out_root}")
    print(f"[DONE] Manifest: {manifest_path}")
    print(f"[DONE] Summary folder: {summary_dir}")


if __name__ == "__main__":
    main()

