"""
Generate a chip population by interpolating an ngspice-tabulated Ioff(T, dVth) surface.

First create the real table with this SAME script:
    python mc_from_table.py --sweep --model-dir . --output ioff_table.csv
The model directory must contain:
    45nm_HP_nmos_ref_param.pm

Then generate a population:
    python mc_from_table.py ioff_table.csv 1000 0
    python mc_from_table.py ioff_table.csv 1000 20
Optional temperature range:
    --temp-range 0 100
Optional output:
    --output chips.csv

Default population temperature is 27 C so the sigma_global=0 class means can be
checked against the manuscript's nominal-temperature Table 5. Use --temp-range
0 100 only for a temperature-distributed population study.

The sweep mode performs one ngspice process per temperature and sweeps the model
VTH0 parameter over -150..+150 mV. It requires ngspice on PATH.
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

SIG_DEV_MV = 11.86
K_PAIRS = 4
CLASS_BINS = {0: (0.0, 0.0), 1: (5.0, 20.0),
              2: (20.0, 45.0), 3: (45.0, 70.0)}
CLASS_NAMES = {0: "fresh", 1: "light", 2: "moderate", 3: "severe"}
VTH0_NOMINAL_V = 0.46893
W_UM = 3.2
L_UM = 0.045


def find_model(model_dir):
    p = Path(model_dir).expanduser().resolve() / "45nm_HP_nmos_ref_param.pm"
    if not p.is_file():
        raise FileNotFoundError(
            f"Could not find {p}. Run from the directory containing "
            "45nm_HP_nmos_ref_param.pm or pass --model-dir."
        )
    return p


def parse_current(output, marker):
    lines = output.splitlines()
    for i, line in enumerate(lines):
        if marker in line:
            for candidate in lines[i + 1:i + 8]:
                m = re.search(
                    r"i\s*\(\s*vd\s*\)\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)",
                    candidate, re.I
                )
                if m:
                    return abs(float(m.group(1)))
    # Fallback: collect ngspice's printed current records.
    matches = re.findall(
        r"i\s*\(\s*vd\s*\)\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)",
        output, re.I
    )
    if matches:
        return abs(float(matches[-1]))
    raise RuntimeError(f"Could not parse current for {marker}.\nngspice output:\n{output[-4000:]}")


def run_temperature_sweep(model_path, temp_c, dvth_values, ngspice="ngspice"):
    model_text = model_path.read_text()
    # The model card defines vth0 = {vth0_ref}; set its nominal parameter explicitly.
    if not re.search(r"(?im)^\s*\.param\s+vth0_ref\s*=", model_text):
        raise ValueError("Reference model card lacks the expected .param vth0_ref definition.")
    model_text = re.sub(
        r"(?im)^\s*\.param\s+vth0_ref\s*=.*$",
        f".param vth0_ref = {VTH0_NOMINAL_V:.8f}",
        model_text,
        count=1,
    )
    currents = []
    with tempfile.TemporaryDirectory(prefix="sram_ioff_") as td:
        td = Path(td)
        local_model = td / "45nm_HP_nmos_ref_param.pm"
        local_model.write_text(model_text)
        commands = []
        markers = []
        for idx, dvth in enumerate(dvth_values):
            marker = f"POINT_{idx:04d}"
            markers.append(marker)
            vth = VTH0_NOMINAL_V + float(dvth) / 1000.0
            commands.extend([
                f"altermod nmos_ref vth0={vth:.9f}",
                "op",
                f"echo {marker}",
                "print i(Vd)",
            ])
        netlist = f"""
.include "{local_model.as_posix()}"
M1 d 0 0 0 nmos_ref L={L_UM}u W={W_UM}u
Vd d 0 DC 1.0
.temp {float(temp_c):.6f}
.control
set noaskquit
{"".join(cmd + chr(10) for cmd in commands)}
quit
.endc
.end
"""
        net = td / "sweep.sp"
        net.write_text(netlist)
        proc = subprocess.run(
            [ngspice, "-b", str(net)], capture_output=True, text=True, check=False
        )
        output = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0 or re.search(r"(?im)^\\s*(?:Error:|fatal:)", output):
            raise RuntimeError(
                f"ngspice failed at T={temp_c} C (exit {proc.returncode}).\n{output[-5000:]}"
            )
        for marker in markers:
            currents.append(parse_current(output, marker))
    return np.asarray(currents, dtype=float)


def build_table(model_dir, output, t_min=0, t_max=100, t_step=5,
                v_min=-150, v_max=150, v_step=1, ngspice="ngspice"):
    if shutil.which(ngspice) is None:
        raise FileNotFoundError(f"'{ngspice}' was not found on PATH.")
    model_path = find_model(model_dir)
    temps = np.arange(t_min, t_max + 0.5 * t_step, t_step, dtype=float)
    dvths = np.arange(v_min, v_max + 0.5 * v_step, v_step, dtype=float)
    rows = []
    for j, temp in enumerate(temps, 1):
        print(f"ngspice temperature {j}/{len(temps)}: {temp:g} C", flush=True)
        currents = run_temperature_sweep(model_path, temp, dvths, ngspice)
        if not np.all(np.isfinite(currents)) or np.any(currents <= 0):
            raise RuntimeError(f"Non-positive/non-finite Ioff encountered at {temp:g} C.")
        rows.extend((temp, v, i) for v, i in zip(dvths, currents))
    tab = pd.DataFrame(rows, columns=["temp_C", "dvth_mV", "I_off_A"])
    tab.to_csv(output, index=False)
    print(f"Saved {len(tab)} ngspice points to {output}")
    print(tab.groupby("temp_C").I_off_A.agg(["min", "max"]).to_string())


def make_interpolator(tab):
    required = {"temp_C", "dvth_mV", "I_off_A"}
    if required - set(tab.columns):
        raise ValueError(f"Table must contain columns {sorted(required)}.")
    tab = tab.copy()
    for c in required:
        tab[c] = pd.to_numeric(tab[c], errors="coerce")
    if tab[list(required)].isna().any().any() or (tab.I_off_A <= 0).any():
        raise ValueError("Ioff table contains invalid values.")
    if tab.duplicated(["temp_C", "dvth_mV"]).any():
        raise ValueError("Duplicate (temp_C, dvth_mV) grid points found.")
    temps = np.sort(tab.temp_C.unique())
    dvths = np.sort(tab.dvth_mV.unique())
    if len(temps) < 2 or len(dvths) < 2:
        raise ValueError("Need at least a 2x2 temperature/threshold grid.")
    pivot = tab.pivot(index="temp_C", columns="dvth_mV", values="I_off_A")
    pivot = pivot.reindex(index=temps, columns=dvths)
    if pivot.isna().any().any():
        raise ValueError("Ioff table is not a complete rectangular grid.")
    log_i = np.log(pivot.to_numpy(dtype=float))
    interp = RegularGridInterpolator(
        (temps, dvths), log_i, method="linear", bounds_error=True
    )

    def ioff(temp, dvth):
        pts = np.column_stack([np.asarray(temp, dtype=float),
                               np.asarray(dvth, dtype=float)])
        return np.exp(interp(pts))
    return ioff, (temps[0], temps[-1]), (dvths[0], dvths[-1])


def generate_population(ioff, n_per_class=1000, sigma_global_mv=0.0,
                       temp_range=(27.0, 27.0), seed=42):
    rng = np.random.default_rng(seed)
    classes = np.repeat(np.arange(4), n_per_class)
    n = len(classes)
    lo = np.array([CLASS_BINS[c][0] for c in classes])
    hi = np.array([CLASS_BINS[c][1] for c in classes])
    dvth = rng.uniform(lo, hi)
    if temp_range[0] == temp_range[1]:
        temp = np.full(n, temp_range[0], dtype=float)
    else:
        temp = rng.uniform(temp_range[0], temp_range[1], n)
    global_shift = rng.normal(0.0, sigma_global_mv, n)

    iref_pairs = np.empty((n, K_PAIRS), dtype=float)
    itarget_pairs = np.empty((n, K_PAIRS), dtype=float)
    for k in range(K_PAIRS):
        ref_mismatch = rng.normal(0.0, SIG_DEV_MV, n)
        target_mismatch = rng.normal(0.0, SIG_DEV_MV, n)
        ref_vth = global_shift + ref_mismatch
        target_vth = global_shift + target_mismatch + dvth
        iref_pairs[:, k] = ioff(temp, ref_vth)
        itarget_pairs[:, k] = ioff(temp, target_vth)

    # Match the manuscript's K-pair aggregation: average pair currents and pair ratios.
    iref = iref_pairs.mean(axis=1)
    itarget = itarget_pairs.mean(axis=1)
    ratio = (itarget_pairs / iref_pairs).mean(axis=1)
    return pd.DataFrame({
        "cls": classes,
        "class_name": [CLASS_NAMES[c] for c in classes],
        "T_C": temp,
        "dvth_mV": dvth,
        "global_shift_mV": global_shift,
        "I_ref": iref,
        "I_target": itarget,
        "R": ratio,
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="ngspice table CSV")
    ap.add_argument("n_per_class", nargs="?", type=int, default=1000)
    ap.add_argument("sigma_global_mV", nargs="?", type=float, default=0.0)
    ap.add_argument("--sweep", action="store_true",
                    help="run ngspice and build the Ioff table instead of Monte Carlo")
    ap.add_argument("--model-dir", default=".", help="directory containing the reference PTM model card")
    ap.add_argument("--output", default=None, help="output CSV path")
    ap.add_argument("--temp-range", nargs=2, type=float, metavar=("MIN_C", "MAX_C"))
    ap.add_argument("--t-step", type=float, default=5.0)
    ap.add_argument("--v-step", type=float, default=1.0)
    ap.add_argument("--ngspice", default="ngspice")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.sweep:
        out = args.output or args.csv or "ioff_table.csv"
        build_table(args.model_dir, out, t_step=args.t_step,
                    v_step=args.v_step, ngspice=args.ngspice)
        return
    if not args.csv:
        ap.error("Provide ioff_table.csv or use --sweep.")
    if args.n_per_class < 5:
        ap.error("n_per_class must be at least 5.")
    temp_range = tuple(args.temp_range) if args.temp_range else (27.0, 27.0)
    if temp_range[0] > temp_range[1]:
        ap.error("--temp-range MIN_C must be <= MAX_C.")
    tab = pd.read_csv(args.csv)
    ioff, trange, vrange = make_interpolator(tab)
    if temp_range[0] < trange[0] or temp_range[1] > trange[1]:
        ap.error(f"Requested temperatures exceed table bounds {trange}.")
    # Three-sigma guard: prevent silent clipping/extrapolation of mismatch tails.
    max_shift = 70.0 + 3.0 * np.sqrt(args.sigma_global_mV**2 + SIG_DEV_MV**2)
    if max_shift > max(abs(vrange[0]), abs(vrange[1])):
        raise ValueError(
            f"Threshold sweep {vrange} mV may not cover sampled shifts. "
            "Widen the ngspice sweep; no clipping or extrapolation is performed."
        )
    df = generate_population(ioff, args.n_per_class, args.sigma_global_mV,
                              temp_range, args.seed)
    out = args.output or "chips.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} chips to {out}")
    print(f"Temperature range: {temp_range} C | sigma_global: {args.sigma_global_mV:g} mV")
    print("\nClass ratio summary:")
    print(df.groupby(["cls", "class_name"]).R.agg(["count", "mean", "std"]).round(4).to_string())
    print("\nClass current summary (A):")
    print(df.groupby(["cls", "class_name"])[["I_ref", "I_target"]].mean().to_string())
    print("\nTwo-feature and single-feature baselines:")
    try:
        from .feature_baselines import evaluate
    except ImportError:
        from feature_baselines import evaluate
    print(evaluate(df, reps=10, seed=args.seed).to_string(index=False))


if __name__ == "__main__":
    main()
