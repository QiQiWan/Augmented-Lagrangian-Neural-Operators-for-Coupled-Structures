#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""eval_cno_v44_weakform.py

Evaluate v44 weakform CNO model checkpoints produced by train_cno_v44_weakform.py.

This evaluator is *architecture-aligned* with the training code:
- Uses train_cno_v44_weakform.OperatorNetWeak
- Uses train_cno_v44_weakform.build_input_channels (C_in=17)
- Uses the same min-max normalization mapping (encode to [-1,1], decode back)

Key metrics (physical units):
- wRMSE / wMAE: mm (left/right wall separately)
- delta_err_abs: |(wr-wl)_pred - (wr-wl)_true| at supports, mm
- compat_abs: |(wr-wl)_pred - comp_eff * Ns_true| at supports, mm  (optional diagnostic)
- Ns_MAE: MN, where Ns_pred is *derived* from delta_pred / comp_eff (comp_eff uses theta scaling)
- M/V RMSE: MN*m and MN (profiles)

Notes:
- Supports are encoded by depths (m) and compliance comp_si (m/N) with a mask.
- Support stiffness scaling uses theta[:,1] (s_comp), consistent with training.

Example:
  python eval_cno_v44_weakform.py \
    --data_glob "data_retaining/*.h5" \
    --split_npz splits/split_retaining_v44.npz \
    --ckpt runs/retaining_v44_fast/best.pt \
    --norm_json runs/retaining_v44_fast/norm.json \
    --splits val,test \
    --batch_size 256 --num_workers 8 --device cuda \
    --max_samples 20000
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import h5py
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader

import train_cno_v44_weakform as tr


# -----------------------------
# Dataset index helper
# -----------------------------

class ShardIndex:
    def __init__(self, shard_paths: List[str]):
        self.shard_paths = shard_paths
        self.starts: List[int] = []
        self.counts: List[int] = []
        s = 0
        for p in shard_paths:
            with h5py.File(p, "r") as f:
                n = int(f["outputs_ml"]["wl"].shape[0])
            self.starts.append(s)
            self.counts.append(n)
            s += n
        self.total = s

    def locate(self, g: int) -> Tuple[int, int]:
        for fid, (st, n) in enumerate(zip(self.starts, self.counts)):
            if st <= g < st + n:
                return fid, g - st
        raise IndexError(f"global index out of range: {g} / total={self.total}")


class V44H5Dataset(Dataset):
    def __init__(self, shard_paths: List[str], indices: np.ndarray):
        self.index = ShardIndex(shard_paths)
        self.shard_paths = shard_paths
        self.indices = indices.astype(np.int64)
        self._handles = None
        with h5py.File(shard_paths[0], "r") as f0:
            self.nz = int(f0["x"].shape[0])
            self.max_sup = int(f0["supports"]["depths"].shape[1])

    def __len__(self):
        return int(self.indices.shape[0])

    def _get_handles(self):
        if self._handles is None:
            # swmr is unnecessary here; keep default
            self._handles = [h5py.File(p, "r") for p in self.shard_paths]
        return self._handles

    def __getitem__(self, i):
        g = int(self.indices[i])
        fid, lid = self.index.locate(g)
        f = self._get_handles()[fid]

        x = f["x"][...]  # (nz,)

        gfm = f["fields_ml"]
        glm = f["loads_ml"]
        gsfm = f["support_fields_ml"]

        gamma = gfm["gamma"][lid]
        E = gfm["E"][lid]
        c = gfm["c"][lid]
        K0 = f["fields_si"]["K0"][lid].astype(np.float32)

        ql0 = glm["q_l"][lid]
        qr0 = glm["q_r"][lid]
        comp_prof0 = gsfm["compliance_profile"][lid]

        gs = f["supports"]
        depths = gs["depths"][lid]
        comp_si_nom = gs["compliance"][lid]
        mask = gs["mask"][lid]
        n_sup = gs["n_supports"][lid].astype(np.int64)

        gss = f["scalars_si"]
        Lmax = gss["Lmax"][lid].astype(np.float32)
        EI_l_nom = gss["EI_l"][lid].astype(np.float32)
        EI_r_nom = gss["EI_r"][lid].astype(np.float32)

        if "closures" in f and "theta" in f["closures"]:
            theta = f["closures"]["theta"][lid].astype(np.float32)
        else:
            theta = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)

        gom = f["outputs_ml"]
        wl = gom["wl"][lid]
        wr = gom["wr"][lid]
        Ml = gom["Ml"][lid]
        Mr = gom["Mr"][lid]
        Vl = gom["Vl"][lid]
        Vr = gom["Vr"][lid]
        Ns = gom["Ns"][lid]

        return {
            "x": x.astype(np.float32),
            "in_prof": np.stack([gamma, E, c, K0, ql0, qr0, comp_prof0], axis=0).astype(np.float32),  # (7,nz)
            "depths": depths.astype(np.float32),        # (S,)
            "comp_si": comp_si_nom.astype(np.float32),  # (S,)
            "mask_sup": mask.astype(np.float32),        # (S,)
            "n_sup": n_sup,
            "scalars": np.array([Lmax, EI_l_nom, EI_r_nom], dtype=np.float32),
            "out_prof": np.stack([wl, wr, Ml, Mr, Vl, Vr], axis=0).astype(np.float32),  # (6,nz)
            "Ns": Ns.astype(np.float32),                # (S,) in MN
            "theta": theta.astype(np.float32),          # (4,)
            "gid": np.int64(g),
        }

    def close(self):
        if self._handles is not None:
            for h in self._handles:
                try:
                    h.close()
                except Exception:
                    pass
            self._handles = None


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    def stack(key, dtype=torch.float32):
        arr = np.stack([b[key] for b in batch], 0)
        return torch.tensor(arr, dtype=dtype)

    return {
        "x": stack("x", torch.float32),                 # (B,nz)
        "in_prof": stack("in_prof", torch.float32),     # (B,7,nz)
        "depths": stack("depths", torch.float32),       # (B,S)
        "comp_si": stack("comp_si", torch.float32),     # (B,S)
        "mask_sup": stack("mask_sup", torch.float32),   # (B,S)
        "n_sup": torch.tensor(np.array([b["n_sup"] for b in batch], np.int64)),
        "scalars": stack("scalars", torch.float32),     # (B,3)
        "out_prof": stack("out_prof", torch.float32),   # (B,6,nz)
        "Ns": stack("Ns", torch.float32),               # (B,S)
        "theta": stack("theta", torch.float32),         # (B,4)
        "gid": torch.tensor(np.array([b["gid"] for b in batch], np.int64)),
    }


# -----------------------------
# Helpers
# -----------------------------

def parse_multi_glob(s: str) -> List[str]:
    # allow comma/semicolon separated globs
    parts = []
    for sep in [",", ";"]:
        if sep in s:
            parts = [p.strip() for p in s.split(sep) if p.strip()]
            break
    if not parts:
        parts = [s]
    out: List[str] = []
    for p in parts:
        out.extend(glob.glob(p))
    out = sorted(list(dict.fromkeys(out)))
    return out


def load_split(path: str) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def interp1d_linear(x: torch.Tensor, y: torch.Tensor, xq: torch.Tensor) -> torch.Tensor:
    """Linear interpolation.

    x: (nz,) ascending
    y: (B,nz)
    xq: (B,S)

    return: (B,S)
    """
    xq = torch.clamp(xq, x[0], x[-1])
    idx = torch.searchsorted(x, xq, right=False)  # (B,S)
    idx = torch.clamp(idx, 1, x.numel() - 1)
    x_l = x[idx - 1]
    x_r = x[idx]
    y_l = torch.gather(y, 1, idx - 1)
    y_r = torch.gather(y, 1, idx)
    t = (xq - x_l) / (x_r - x_l + 1e-12)
    return y_l + t * (y_r - y_l)


def quantiles_np(a: np.ndarray, qs=(0.5, 0.9, 0.99, 1.0)) -> Dict[str, float]:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {("max" if q >= 1.0 else f"p{int(q*100):02d}"): float("nan") for q in qs}
    out: Dict[str, float] = {}
    for q in qs:
        if q >= 1.0:
            out["max"] = float(np.max(a))
        else:
            out[f"p{int(q*100):02d}"] = float(np.quantile(a, q))
    return out


def infer_n_blocks_from_state(sd: Dict[str, torch.Tensor]) -> int:
    # keys like "blocks.0.net.0.weight"
    pat = re.compile(r"^blocks\.(\d+)\.")
    idxs = []
    for k in sd.keys():
        m = pat.match(k)
        if m:
            idxs.append(int(m.group(1)))
    return (max(idxs) + 1) if idxs else 6


def load_ckpt(path: str) -> Dict:
    # weights_only=True would drop non-tensor objects (e.g., args); we want args if present
    return torch.load(path, map_location="cpu")


def build_model_from_ckpt(ckpt: Dict) -> torch.nn.Module:
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    stem_w = sd["stem.weight"]
    c_hidden = int(stem_w.shape[0])
    c_in = int(stem_w.shape[1])
    n_blocks = int(ckpt.get("args", {}).get("n_blocks", infer_n_blocks_from_state(sd))) if isinstance(ckpt, dict) else infer_n_blocks_from_state(sd)
    # output channels
    if "head_prof.weight" in sd:
        c_out_prof = int(sd["head_prof.weight"].shape[0])
    else:
        # legacy naming fallback
        c_out_prof = int(sd.get("head.weight", torch.empty(6, 1, 1)).shape[0])
    model = tr.OperatorNetWeak(c_in=c_in, c_hidden=c_hidden, n_blocks=n_blocks, c_out_prof=c_out_prof)
    return model


# -----------------------------
# Eval loop
# -----------------------------

@torch.no_grad()
def eval_split(model: torch.nn.Module,
               loader: DataLoader,
               xnorm: tr.ChannelMinMax,
               ynorm: tr.ChannelMinMax,
               device: torch.device,
               max_batches: int = 0,
               save_per_sample: bool = False,
               support_writer=None) -> Tuple[Dict, Optional[List[Dict]]]:
    """
    support_writer: a csv.DictWriter opened by main(), or None.
      If provided, writes one row per active support point:
      gid, sid, delta_err_abs_mm, compat_abs_mm, Ns_abs_MN
    """

    model.eval()

    w_rmse_L_list, w_rmse_R_list = [], []
    w_mae_L_list, w_mae_R_list = [], []
    rel_point_buf = []

    # distributions over supports (flattened)
    delta_err_abs_list = []
    compat_abs_list = []
    ns_abs_list = []

    M_rmse_L_list, M_rmse_R_list = [], []
    V_rmse_L_list, V_rmse_R_list = [], []

    per_sample_rows = [] if save_per_sample else None

    for bi, batch in enumerate(loader):
        if max_batches > 0 and bi >= max_batches:
            break

        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

        xin = tr.build_input_channels(batch)      # (B,17,nz) physical
        xin_n = xnorm.encode(xin)                 # (B,17,nz) normalized [-1,1]

        y_true = batch["out_prof"]                # (B,6,nz) physical
        Ns_true = batch["Ns"]                     # (B,S) MN
        depths = batch["depths"]                  # (B,S) m
        comp_si_nom = batch["comp_si"]            # (B,S) m/N
        mask_sup = batch["mask_sup"]              # (B,S)
        theta = batch["theta"]                    # (B,4)
        gid_np = batch["gid"].detach().cpu().numpy()

        y_pred_n = model(xin_n)
        y_pred = ynorm.decode(y_pred_n.float())   # physical

        wl_p, wr_p = y_pred[:, 0, :], y_pred[:, 1, :]
        wl_t, wr_t = y_true[:, 0, :], y_true[:, 1, :]

        # per-sample w errors over z (mm already)
        errL = wl_p - wl_t
        errR = wr_p - wr_t
        rmseL = torch.sqrt(torch.mean(errL ** 2, dim=1))
        rmseR = torch.sqrt(torch.mean(errR ** 2, dim=1))
        maeL = torch.mean(torch.abs(errL), dim=1)
        maeR = torch.mean(torch.abs(errR), dim=1)

        w_rmse_L_list.append(rmseL.detach().cpu().numpy())
        w_rmse_R_list.append(rmseR.detach().cpu().numpy())
        w_mae_L_list.append(maeL.detach().cpu().numpy())
        w_mae_R_list.append(maeR.detach().cpu().numpy())

        # pointwise relative abs error (diagnostic; beware near zero)
        relL = torch.abs(errL) / (torch.abs(wl_t) + 1e-6)
        relR = torch.abs(errR) / (torch.abs(wr_t) + 1e-6)
        rel_point_buf.append(torch.cat([relL.reshape(-1), relR.reshape(-1)], dim=0).detach().cpu().numpy())

        # supports: interpolate
        zgrid = batch["x"][0]  # (nz,)
        wl_p_s = interp1d_linear(zgrid, wl_p, depths)
        wr_p_s = interp1d_linear(zgrid, wr_p, depths)
        wl_t_s = interp1d_linear(zgrid, wl_t, depths)
        wr_t_s = interp1d_linear(zgrid, wr_t, depths)

        delta_p = (wr_p_s - wl_p_s)               # mm
        delta_t = (wr_t_s - wl_t_s)               # mm

        # delta error at supports: |delta_pred - delta_true|
        dlt_err_abs = torch.abs(delta_p - delta_t) * mask_sup

        # comp scaling: comp_eff = comp_nom * s_comp
        s_comp = theta[:, 1].view(-1, 1)
        comp_si_eff = comp_si_nom * s_comp        # (B,S) m/N

        # Ns_pred derived from delta_pred / comp_eff
        delta_m = delta_p / 1000.0                # mm->m
        Ns_pred_N = delta_m / (comp_si_eff + 1e-30)
        Ns_pred_MN = Ns_pred_N / 1e6

        ns_abs = torch.abs(Ns_pred_MN - Ns_true) * mask_sup

        # compat residual diagnostic (uses true Ns)
        compat_mm = delta_p - (comp_si_eff * (Ns_true * 1e6)) * 1000.0  # mm
        compat_abs = torch.abs(compat_mm) * mask_sup

        # store support-level distributions (flatten active points)
        delta_err_abs_list.append(dlt_err_abs[mask_sup > 0.5].detach().cpu().numpy())
        ns_abs_list.append(ns_abs[mask_sup > 0.5].detach().cpu().numpy())
        compat_abs_list.append(compat_abs[mask_sup > 0.5].detach().cpu().numpy())

        # write per-support CSV rows if requested
        if support_writer is not None:
            B, S = mask_sup.shape
            mask_cpu = mask_sup.detach().cpu().numpy()
            dlt_cpu = dlt_err_abs.detach().cpu().numpy()
            ns_cpu = ns_abs.detach().cpu().numpy()
            comp_cpu = compat_abs.detach().cpu().numpy()
            for b in range(B):
                g = int(gid_np[b])
                for sid in range(S):
                    if mask_cpu[b, sid] > 0.5:
                        support_writer.writerow({
                            "gid": g,
                            "sid": int(sid),
                            "delta_err_abs_mm": float(dlt_cpu[b, sid]),
                            "compat_abs_mm": float(comp_cpu[b, sid]),
                            "Ns_abs_MN": float(ns_cpu[b, sid]),
                        })

        # M/V profile RMSE over z
        Ml_p, Mr_p, Vl_p, Vr_p = y_pred[:, 2, :], y_pred[:, 3, :], y_pred[:, 4, :], y_pred[:, 5, :]
        Ml_t, Mr_t, Vl_t, Vr_t = y_true[:, 2, :], y_true[:, 3, :], y_true[:, 4, :], y_true[:, 5, :]

        M_rmse_L_list.append(torch.sqrt(torch.mean((Ml_p - Ml_t) ** 2, dim=1)).detach().cpu().numpy())
        M_rmse_R_list.append(torch.sqrt(torch.mean((Mr_p - Mr_t) ** 2, dim=1)).detach().cpu().numpy())
        V_rmse_L_list.append(torch.sqrt(torch.mean((Vl_p - Vl_t) ** 2, dim=1)).detach().cpu().numpy())
        V_rmse_R_list.append(torch.sqrt(torch.mean((Vr_p - Vr_t) ** 2, dim=1)).detach().cpu().numpy())

        # per-sample CSV: add aggregated support metrics (mean/p90 per sample)
        if save_per_sample and per_sample_rows is not None:
            # aggregate over supports per sample
            # (avoid empty supports via denom)
            denom = torch.sum(mask_sup, dim=1).clamp_min(1.0)
            dlt_mean = torch.sum(dlt_err_abs, dim=1) / denom
            ns_mean = torch.sum(ns_abs, dim=1) / denom
            comp_mean = torch.sum(compat_abs, dim=1) / denom

            # also p90 per sample across supports (small S so sort ok)
            # use masked fill
            big = torch.full_like(mask_sup, float("nan"))
            dlt_m = torch.where(mask_sup > 0.5, dlt_err_abs, big)
            ns_m = torch.where(mask_sup > 0.5, ns_abs, big)
            comp_m = torch.where(mask_sup > 0.5, compat_abs, big)

            def p90_row(a):
                # a: (B,S) with nan
                out = []
                a_cpu = a.detach().cpu().numpy()
                for row in a_cpu:
                    r = row[np.isfinite(row)]
                    out.append(float(np.quantile(r, 0.9)) if r.size else float("nan"))
                return np.array(out, dtype=np.float64)

            dlt_p90 = p90_row(dlt_m)
            ns_p90 = p90_row(ns_m)
            comp_p90 = p90_row(comp_m)

            for j in range(wl_p.shape[0]):
                per_sample_rows.append({
                    "gid": int(gid_np[j]),
                    "w_rmse_L_mm": float(rmseL[j].cpu().item()),
                    "w_rmse_R_mm": float(rmseR[j].cpu().item()),
                    "w_mae_L_mm": float(maeL[j].cpu().item()),
                    "w_mae_R_mm": float(maeR[j].cpu().item()),
                    "delta_err_abs_mm_mean": float(dlt_mean[j].cpu().item()),
                    "delta_err_abs_mm_p90": float(dlt_p90[j]),
                    "compat_abs_mm_mean": float(comp_mean[j].cpu().item()),
                    "compat_abs_mm_p90": float(comp_p90[j]),
                    "Ns_abs_MN_mean": float(ns_mean[j].cpu().item()),
                    "Ns_abs_MN_p90": float(ns_p90[j]),
                })

    def cat(list_of_arr):
        return np.concatenate(list_of_arr) if list_of_arr else np.array([], dtype=np.float32)

    w_rmse_L = cat(w_rmse_L_list)
    w_rmse_R = cat(w_rmse_R_list)
    w_mae_L = cat(w_mae_L_list)
    w_mae_R = cat(w_mae_R_list)
    rel_all = cat(rel_point_buf)

    delta_err_abs = cat(delta_err_abs_list)
    ns_abs = cat(ns_abs_list)
    compat_abs = cat(compat_abs_list)

    M_rmse_L = cat(M_rmse_L_list)
    M_rmse_R = cat(M_rmse_R_list)
    V_rmse_L = cat(V_rmse_L_list)
    V_rmse_R = cat(V_rmse_R_list)

    summary = {
        "w_rmse_L_mm_mean": float(np.mean(w_rmse_L)) if w_rmse_L.size else float("nan"),
        "w_rmse_R_mm_mean": float(np.mean(w_rmse_R)) if w_rmse_R.size else float("nan"),
        "w_mae_L_mm_mean": float(np.mean(w_mae_L)) if w_mae_L.size else float("nan"),
        "w_mae_R_mm_mean": float(np.mean(w_mae_R)) if w_mae_R.size else float("nan"),
        "w_rel_abs_point_mean": float(np.mean(rel_all)) if rel_all.size else float("nan"),
        "w_rel_abs_point_p90": float(np.quantile(rel_all, 0.90)) if rel_all.size else float("nan"),

        "delta_err_abs_mm": {"mean": float(np.mean(delta_err_abs)) if delta_err_abs.size else float("nan"),
                             **quantiles_np(delta_err_abs)},
        "compat_abs_mm": {"mean": float(np.mean(compat_abs)) if compat_abs.size else float("nan"),
                          **quantiles_np(compat_abs)},
        "Ns_abs_MN": {"mean": float(np.mean(ns_abs)) if ns_abs.size else float("nan"),
                      **quantiles_np(ns_abs)},

        "M_rmse_L_MNm_mean": float(np.mean(M_rmse_L)) if M_rmse_L.size else float("nan"),
        "M_rmse_R_MNm_mean": float(np.mean(M_rmse_R)) if M_rmse_R.size else float("nan"),
        "V_rmse_L_MN_mean": float(np.mean(V_rmse_L)) if V_rmse_L.size else float("nan"),
        "V_rmse_R_MN_mean": float(np.mean(V_rmse_R)) if V_rmse_R.size else float("nan"),

        "n_samples": int(w_rmse_L.size),
        "n_support_points": int(delta_err_abs.size),
    }

    return summary, per_sample_rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_glob", type=str, required=True,
                    help="e.g. data_retaining/*.h5 or multiple globs separated by comma/semicolon")
    ap.add_argument("--split_npz", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True, help="path to best.pt/last.pt")
    ap.add_argument("--norm_json", type=str, required=True)
    ap.add_argument("--splits", type=str, default="val", help="comma-separated: train,val,test")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--max_samples", type=int, default=0,
                    help="if >0, subsample this many samples from each split")
    ap.add_argument("--max_batches", type=int, default=0, help="if >0, stop after this many batches")
    ap.add_argument("--save_json", type=str, default="", help="output json path; default alongside ckpt")
    ap.add_argument("--save_csv", type=str, default="", help="optional per-sample CSV path")
    ap.add_argument("--save_support_csv", type=str, default="",
                help="optional per-support CSV path (one row per active support point).")
    args = ap.parse_args()

    shard_paths = parse_multi_glob(args.data_glob)
    if not shard_paths:
        raise FileNotFoundError(f"No shards matched: {args.data_glob}")

    split = load_split(args.split_npz)

    with open(args.norm_json, "r", encoding="utf-8") as f:
        nd = json.load(f)
    xnorm = tr.ChannelMinMax.from_json(nd["xnorm"])
    ynorm = tr.ChannelMinMax.from_json(nd["ynorm"])

    ckpt = load_ckpt(args.ckpt)
    model = build_model_from_ckpt(ckpt)

    # strict load (now keys match: head_prof, stem kernel=1, c_in=17)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model.to(device)

    wanted = [s.strip() for s in args.splits.split(",") if s.strip()]
    out_all = {"ckpt": args.ckpt, "norm_json": args.norm_json, "split_npz": args.split_npz, "results": {}}

    for sp in wanted:
        key = f"{sp}_global"
        if key not in split:
            print(f"[WARN] split does not contain {key}; skipping")
            continue

        idx = split[key]
        if args.max_samples > 0 and idx.shape[0] > args.max_samples:
            rs = np.random.RandomState(123)
            idx = rs.choice(idx, size=args.max_samples, replace=False)

        ds = V44H5Dataset(shard_paths, idx)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_fn,
            drop_last=False,
        )

        support_writer = None
        support_csv_path = ""
        sf = None
        if args.save_support_csv:
            support_csv_path = args.save_support_csv
            if len(wanted) > 1:
                root, ext = os.path.splitext(support_csv_path)
                support_csv_path = f"{root}_{sp}{ext or '.csv'}"
            os.makedirs(os.path.dirname(support_csv_path) or ".", exist_ok=True)
            import csv
            sf = open(support_csv_path, "w", newline="", encoding="utf-8")
            support_writer = csv.DictWriter(sf, fieldnames=["gid", "sid", "delta_err_abs_mm", "compat_abs_mm", "Ns_abs_MN"])
            support_writer.writeheader()

        summary, rows = eval_split(
            model, loader, xnorm, ynorm, device,
            max_batches=args.max_batches,
            save_per_sample=bool(args.save_csv),
            support_writer=support_writer
        )

        if support_writer is not None:
            sf.close()
            print(f"Saved per-support CSV: {support_csv_path}")

        out_all["results"][sp] = summary
        ds.close()


        print(
            f"[{sp}] wMAE(mm) L={summary['w_mae_L_mm_mean']:.3f} R={summary['w_mae_R_mm_mean']:.3f} | "
            f"wRMSE(mm) L={summary['w_rmse_L_mm_mean']:.3f} R={summary['w_rmse_R_mm_mean']:.3f} | "
            f"deltaErr(mm) mean={summary['delta_err_abs_mm']['mean']:.3f} p90={summary['delta_err_abs_mm'].get('p90', float('nan')):.3f} | "
            f"NsMAE(MN) mean={summary['Ns_abs_MN']['mean']:.4f} | n={summary['n_samples']}"
        )

        if args.save_csv and rows is not None:
            import csv
            csv_path = args.save_csv
            if len(wanted) > 1:
                root, ext = os.path.splitext(csv_path)
                csv_path = f"{root}_{sp}{ext or '.csv'}"
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["gid"])
                w.writeheader()
                for r in rows:
                    w.writerow(r)
            print(f"Saved per-sample CSV: {csv_path}")

    if not args.save_json:
        out_dir = os.path.dirname(args.ckpt) or "."
        out_name = os.path.splitext(os.path.basename(args.ckpt))[0] + "_eval.json"
        save_json = os.path.join(out_dir, out_name)
    else:
        save_json = args.save_json

    os.makedirs(os.path.dirname(save_json) or ".", exist_ok=True)
    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(out_all, f, indent=2)
    print(f"Saved summary JSON: {save_json}")


if __name__ == "__main__":
    main()
