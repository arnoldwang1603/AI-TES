"""Checks of the Round 13 division modes on the real training files (no training, no test set).
For each divisor (kelvin_step, kelvin_init):
  1. fitted mean / sd equal an independent float64 computation;
  2. the exact head output reconstructs every temperature;
  3. LOSS_SPACE=ratio equals k * mean(w_c * |ratio error|) computed directly from temperatures.
Round 10 divisors (kelvin, celsius20): the reconstruction equals the Round 10 formula bit for bit.
Usage (from src/models/GRU): python round13_normalization/check_round13.py"""
import importlib
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "round13_normalization"))
import run_round13 as r13  # noqa: E402

import numpy as np  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print("%-4s %s %s" % ("ok" if ok else "FAIL", name, detail), flush=True)
    if not ok:
        FAILED.append(name)


def load(**env):
    """Fresh tes_gru under one arm's environment; returns (train module, rollout module, data module)."""
    for k in [k for k in sys.modules if k.startswith("tes_gru")]:
        del sys.modules[k]
    base = {a["arm"]: a for a in r13.p.full_arm_table(r13.p.protocol())}["R3"]["env"]
    os.environ.update(base)
    os.environ.update(dict(DATA_ROOT=r13.r12split.default_data_root(), SPLIT_NAME=r13.r12split.OUT_NAME, TAVG_MASK="",
                           TINNER_MASK="", PHYSICS_CACHE_DIR=r13.NOMINAL, SEEDS="7", SEAL_TEST="1", **env))
    return [importlib.import_module("tes_gru." + m) for m in ("train", "rollout", "data")]


def main():
    import torch
    frames = None
    for ref in ("kelvin_step", "kelvin_init", "kelvin", "celsius20"):
        zero = 273.15 if ref.startswith("kelvin_") else 0.0
        train, rollout, data = load(RATIO_REF=ref, LOSS_SPACE="ratio" if zero else "scaled")
        if frames is None:
            frames, _, _, scaler = data.load_all_data(include_test=False)
        model = type("M", (), {})()
        train.fit_model_constants(model, "forward_direct", frames, scaler)
        head = model.ratio_head
        cols = ("T_inner (C)", "T_outer (C)", "T_avg (C)")
        T = [f[list(cols)].to_numpy(float) for f, _ in frames]
        tin = [f["Input Temperature (C)"].to_numpy(float) for f, _ in frames]
        div = [{"kelvin_init": np.full(len(x) - 1, x[0] + 273.15), "celsius20": np.maximum(x[1:], 20.0)}.get(ref, x[1:] + 273.15) for x in tin]
        y = [(t[1:] + zero) / d[:, None] for t, d in zip(T, div)]
        flat = np.concatenate(y)
        floor = 0.05 / np.concatenate(div).mean() if zero else 0.05
        mu, sd = flat.mean(0), np.maximum(flat.std(0), floor)
        fit = np.array([head["stats"][str(j)] for j in range(3)])
        check(ref + ": mean and sd", np.allclose(fit[:, 0], mu, rtol=1e-10) and np.allclose(fit[:, 1], sd, rtol=1e-10),
              "sd %s" % np.round(sd, 5))

        pick = list(range(0, len(frames), max(1, len(frames) // 24)))
        s_i, m_i = head["input_affine"]
        inp = torch.tensor(np.stack([tin[k] * s_i + m_i for k in pick]), dtype=torch.float32)
        inputs = torch.stack([torch.zeros_like(inp[:, :-1]), inp[:, :-1]], dim=-1)
        z = torch.tensor(np.stack([(y[k] - mu) / sd for k in pick]), dtype=torch.float32)
        rec = rollout.reconstruct_forward_direct(model, z, inputs, None, inp_last=inp[:, -1])
        s = np.array([a[0] for a in head["target_affine"]])
        m = np.array([a[1] for a in head["target_affine"]])
        err = np.abs((rec.double().numpy() - m) / s - np.stack([T[k][1:] for k in pick])).max()
        check(ref + ": exact head gives the temperatures", err < 2e-3, "max error %.1e C" % err)

        if not zero:
            raw = (inp[:, 1:] - m_i) / s_i
            d32 = raw + 273.15 if ref == "kelvin" else raw.clamp_min(20.0)
            old = torch.stack([(head["stats"][str(j)][0] + head["stats"][str(j)][1] * z[..., j]) * d32 * head["target_affine"][j][0]
                               + head["target_affine"][j][1] for j in range(3)], dim=-1)
            check(ref + ": Round 10 reconstruction unchanged", torch.equal(old, rec))
            continue
        w = train.realised_loss_weights(model)
        tgt = torch.tensor(np.stack([T[k][1:] * s + m for k in pick]), dtype=torch.float32)
        noise = torch.randn(tgt.shape, generator=torch.Generator().manual_seed(1)) * 0.05
        got = float(train.weighted_loss(tgt + noise, tgt, weights=rollout.batch_loss_weights(model, w, inputs, inp[:, -1])))
        d = np.stack([div[k] for k in pick])[..., None]
        base = np.array([1.0, 6.0, 3.0])
        k = head["ref_mean"] * (base * s).sum() / base.sum()
        want = k * (base * np.abs(((tgt + noise).double() - tgt.double()).numpy() / s / d)).mean()
        plain = float(train.weighted_loss(tgt + noise, tgt))
        check(ref + ": loss on the ratio", abs(got / want - 1) < 1e-5, "%.6f vs %.6f (default loss %.6f)" % (got, want, plain))
        spread = head["ref_mean"] / np.concatenate(div)
        print("     per-step loss weight relative to the default: %.2f to %.2f" % (spread.min(), spread.max()))
    print("ALL PASS" if not FAILED else "FAILED: %s" % FAILED)
    raise SystemExit(bool(FAILED))


if __name__ == "__main__":
    main()
