
#!/usr/bin/env python3
# calibrate_theta_v44_weakform.py
# Test-time calibration (weak-form model): freeze operator params, optimize low-dim theta to match sparse sensors.

import argparse, glob, os, json
import numpy as np
import torch

from train_cno_v44_weakform import (
    V44H5Dataset, collate_fn, build_input_channels,
    OperatorNetWeak, ChannelMinMax, weak_residual
)

def load_norm(norm_json: str):
    pack = json.load(open(norm_json, "r", encoding="utf-8"))
    xnorm = ChannelMinMax.from_json(pack["xnorm"])
    ynorm = ChannelMinMax.from_json(pack["ynorm"])
    return xnorm, ynorm

def make_sensor_idx(nz: int, K: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(np.arange(nz), size=K, replace=False))
    return idx.astype(np.int64)

def theta_from_raw(raw: torch.Tensor) -> torch.Tensor:
    """
    raw: (B,4)
      - raw[:,:3] -> s = exp(raw)  (positive)
      - raw[:,3]  -> beam_alpha = sigmoid(raw) in [0,1]
    """
    s = torch.exp(raw[:, 0:3])
    beam = torch.sigmoid(raw[:, 3:4])
    return torch.cat([s, beam], dim=1)

@torch.no_grad()
def eval_case(model, xnorm, ynorm, batch, sensor_idx):
    device = next(model.parameters()).device
    for k in batch:
        batch[k] = batch[k].to(device)
    xin = build_input_channels(batch)
    xin_n = xnorm.encode(xin)
    y_pred_n = model(xin_n)
    y_pred = ynorm.decode(y_pred_n)
    wl = y_pred[:, 0]; wr = y_pred[:, 1]
    wl_s = wl[:, sensor_idx]
    wr_s = wr[:, sensor_idx]
    return wl_s, wr_s, y_pred

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--norm_json", type=str, required=True)
    ap.add_argument("--data_glob", type=str, required=True)
    ap.add_argument("--split_npz", type=str, required=True)
    ap.add_argument("--split_key", type=str, default="test_global")
    ap.add_argument("--n_cases", type=int, default=64)

    ap.add_argument("--K", type=int, default=8, help="number of sensor points along depth")
    ap.add_argument("--sensor_seed", type=int, default=0)

    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--prior_w", type=float, default=0.01, help="||theta-1||^2 regularization weight (for s_q,s_comp,s_EI)")
    ap.add_argument("--use_weak", type=int, default=0, help="add weak residual penalty during calibration")
    ap.add_argument("--weak_w", type=float, default=0.05)
    ap.add_argument("--weak_nseg", type=int, default=32)
    ap.add_argument("--weak_nbasis", type=int, default=6)
    ap.add_argument("--weak_q_sign", type=float, default=1.0)
    ap.add_argument("--weak_support_sign", type=float, default=-1.0)
    ap.add_argument("--weak_wall_factor_right", type=float, default=-1.0)

    ap.add_argument("--out_json", type=str, default="calib_results.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    shard_paths = sorted(glob.glob(args.data_glob))
    if len(shard_paths) == 0:
        raise FileNotFoundError(f"No shards matched: {args.data_glob}")

    split = np.load(args.split_npz, allow_pickle=True)
    if args.split_key not in split:
        raise KeyError(f"{args.split_key} not found in {args.split_npz}. Available: {split.files}")
    idx_all = split[args.split_key].astype(np.int64)
    idx = idx_all[:args.n_cases]

    ds = V44H5Dataset(shard_paths, idx)
    # load norm
    xnorm, ynorm = load_norm(args.norm_json)

    # load model
    ckpt = torch.load(args.ckpt, map_location="cpu")
    ck_args = ckpt.get("args", {})
    c_hidden = int(ck_args.get("c_hidden", 128))
    n_blocks = int(ck_args.get("n_blocks", 6))
    model = OperatorNetWeak(c_in=17, c_hidden=c_hidden, n_blocks=n_blocks, c_out_prof=6).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # choose sensor indices on nz grid
    nz = ds.nz
    sensor_idx = make_sensor_idx(nz, args.K, args.sensor_seed)
    sensor_idx_t = torch.tensor(sensor_idx, device=device, dtype=torch.long)

    results = []
    for ci in range(len(ds)):
        sample = ds[ci]
        # build "batch" size 1
        batch = {
            "x": torch.tensor(sample["x"][None, :], device=device),
            "in_prof": torch.tensor(sample["in_prof"][None, :, :], device=device),
            "depths": torch.tensor(sample["depths"][None, :], device=device),
            "comp_si": torch.tensor(sample["comp_si"][None, :], device=device),
            "mask_sup": torch.tensor(sample["mask_sup"][None, :], device=device),
            "scalars": torch.tensor(sample["scalars"][None, :], device=device),
            "out_prof": torch.tensor(sample["out_prof"][None, :, :], device=device),
            "Ns": torch.tensor(sample["Ns"][None, :], device=device),
            "theta": torch.tensor(sample["theta"][None, :], device=device),
        }
        # observations (true)
        y_true = batch["out_prof"]
        wl_true = y_true[:, 0][:, sensor_idx_t]
        wr_true = y_true[:, 1][:, sensor_idx_t]
        y_obs = torch.cat([wl_true, wr_true], dim=1)  # (1,2K)

        # init theta raw around 0 -> exp(0)=1, sigmoid(0)=0.5
        raw = torch.zeros((1,4), device=device, dtype=torch.float32, requires_grad=True)

        opt = torch.optim.Adam([raw], lr=args.lr)

        for _ in range(args.steps):
            opt.zero_grad(set_to_none=True)
            theta = theta_from_raw(raw)  # (1,4)
            batch["theta"] = theta

            xin = build_input_channels(batch)
            xin_n = xnorm.encode(xin)
            y_pred_n = model(xin_n)
            y_pred = ynorm.decode(y_pred_n)

            wl = y_pred[:, 0][:, sensor_idx_t]
            wr = y_pred[:, 1][:, sensor_idx_t]
            yhat = torch.cat([wl, wr], dim=1)

            loss_data = torch.mean((yhat - y_obs) ** 2)

            # prior on s_q,s_comp,s_EI around 1
            loss_prior = args.prior_w * torch.mean((theta[:, 0:3] - 1.0) ** 2)

            loss_weak = torch.tensor(0.0, device=device)
            if args.use_weak != 0:
                # derive Ns from predicted delta at supports with current theta (s_comp matters)
                wl_prof = y_pred[:, 0]; wr_prof = y_pred[:, 1]
                B, nz = wl_prof.shape
                Lm = batch["scalars"][:, 0]
                depths = batch["depths"]
                mask = batch["mask_sup"]
                s_comp = theta[:, 1].view(B, 1)
                comp_si_eff = batch["comp_si"] * s_comp
                z_norm = depths / (Lm.view(B, 1) + 1e-12)
                idxg = torch.clamp((z_norm*(nz-1)).round().long(), 0, nz-1)
                wlb = torch.gather(wl_prof, 1, idxg)
                wrb = torch.gather(wr_prof, 1, idxg)
                delta_pred_mm = (wrb - wlb)
                Ns_N = (delta_pred_mm * 1e-3 / comp_si_eff.clamp_min(1e-12)) * mask

                s_q = theta[:, 0].view(B, 1)
                ql = (batch["in_prof"][:, 4] * s_q) * 1e3
                qr = (batch["in_prof"][:, 5] * s_q) * 1e3
                Vl = (y_pred[:, 4] * 1e6)
                Vr = (y_pred[:, 5] * 1e6)
                RL, FL = weak_residual(Vl, ql, Lm, depths, Ns_N, mask, args.weak_nseg, args.weak_nbasis,
                                       float(args.weak_q_sign), float(args.weak_support_sign)*1.0)
                RR, FR = weak_residual(Vr, qr, Lm, depths, Ns_N, mask, args.weak_nseg, args.weak_nbasis,
                                       float(args.weak_q_sign), float(args.weak_support_sign)*float(args.weak_wall_factor_right))
                loss_weak = 0.5*(torch.mean((RL/FL.view(B,1))**2) + torch.mean((RR/FR.view(B,1))**2))

            loss = loss_data + loss_prior + args.weak_w * loss_weak
            loss.backward()
            opt.step()

        # final evaluation
        theta_hat = theta_from_raw(raw).detach().cpu().numpy().reshape(-1)
        # compute post-calib errors
        batch["theta"] = torch.tensor(theta_hat[None, :], device=device, dtype=torch.float32)
        wl_s, wr_s, y_pred_full = eval_case(model, xnorm, ynorm, batch, sensor_idx_t)
        yhat = torch.cat([wl_s, wr_s], dim=1)
        mse = float(torch.mean((yhat - y_obs).cpu()**2).item())

        results.append({
            "case": int(ci),
            "theta_hat": theta_hat.tolist(),
            "theta_true": sample["theta"].tolist(),
            "sensor_mse": mse,
        })

    ds.close()

    out = {
        "n_cases": len(results),
        "K": args.K,
        "sensor_idx": sensor_idx.tolist(),
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out_json}")

if __name__ == "__main__":
    main()
