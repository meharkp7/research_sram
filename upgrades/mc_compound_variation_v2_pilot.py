"""Per-bit compound-variation tattoo simulation with reserved calibration pilots.

This is a pilot-readback extension of mc_compound_variation_v2.py. It preserves
that script's physical assumptions and random seed, uses 40 scenarios x 32 bits,
and saves both an NPZ archive and a CSV accepted by tattoo_threshold.py.

Run from the directory containing the two 45nm model cards:
    python mc_compound_variation_v2_pilot.py

Outputs:
    phase_compound_variation_pilot_bits.csv
    phase_compound_variation_pilot_bits.npz

No synthetic/demo readbacks are generated: every current is obtained from ngspice.
"""
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 8181
N_SCENARIOS = 40
BITS_PER_SCENARIO = 32
K_PAIRS = 4
N_PILOTS_PER_VALUE = 8
VTH0_REF_NOMINAL = 0.46893
DVTH_BIT1_MV = 60.0
DVTH_BIT0_MV = 0.0
W_UM = 3.2
L_UM = 0.045
AVT_MV_UM = 4.5
SIGMA_LOCAL_MV = AVT_MV_UM / np.sqrt(W_UM * L_UM)
SIGMA_SYSTEMATIC_MV = 0.5 * SIGMA_LOCAL_MV
MEAS_NOISE_REL_STD = 0.02
TEMP_RANGE_C = (0.0, 85.0)
VDD_RANGE_V = (0.9, 1.1)
AGING_YEARS_RANGE = (0.0, 10.0)

NETLIST_TEMPLATE = """.include ./45nm_HP_nmos_ref_param.pm
.include ./45nm_HP_nmos_target_param.pm

.param vth0_ref = {vth0_ref:.9f}
.param vth0_target = {vth0_target:.9f}

Mref    d1 0 0 0 nmos_ref    l=45n w={w_nm:.0f}n
Mtarget d2 0 0 0 nmos_target l=45n w={w_nm:.0f}n

Vref    d1 0 {vdd:.9f}
Vtarget d2 0 {vdd:.9f}

.temp {temp_c:.6f}

.control
op
print i(Vref) i(Vtarget)
.endc
.end
"""


def run_trial(vth0_ref, vth0_target, temp_c, vdd):
    netlist = NETLIST_TEMPLATE.format(
        vth0_ref=vth0_ref,
        vth0_target=vth0_target,
        w_nm=W_UM * 1000.0,
        temp_c=temp_c,
        vdd=vdd,
    )
    with open("_compound_pilot_trial.sp", "w") as f:
        f.write(netlist)
    result = subprocess.run(
        ["ngspice", "-b", "_compound_pilot_trial.sp"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ngspice failed (exit {result.returncode}).\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    i_ref = i_target = None
    for line in result.stdout.splitlines():
        line = line.strip().lower()
        if line.startswith("i(vref)"):
            i_ref = abs(float(line.split("=", 1)[1].strip()))
        elif line.startswith("i(vtarget)"):
            i_target = abs(float(line.split("=", 1)[1].strip()))
    if i_ref is None or i_target is None or i_ref <= 0 or i_target <= 0:
        raise RuntimeError(
            "Could not parse positive reference/target currents.\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return i_ref, i_target


def main():
    for model in ("45nm_HP_nmos_ref_param.pm", "45nm_HP_nmos_target_param.pm"):
        if not Path(model).is_file():
            raise FileNotFoundError(f"Missing {model}; run from the model-card directory.")

    rng = np.random.default_rng(SEED)
    print(
        f"Compound pilot experiment: {N_SCENARIOS} scenarios x {BITS_PER_SCENARIO} bits, "
        f"K={K_PAIRS}, {N_PILOTS_PER_VALUE}+{N_PILOTS_PER_VALUE} pilots/scenario"
    )
    print(
        f"Local sigma={SIGMA_LOCAL_MV:.3f}mV; systematic sigma="
        f"{SIGMA_SYSTEMATIC_MV:.3f}mV; measurement noise={MEAS_NOISE_REL_STD*100:.1f}%"
    )
    print(f"ngspice calls: {N_SCENARIOS * BITS_PER_SCENARIO * K_PAIRS}\n")

    records = []
    conditions = []
    for scenario in range(N_SCENARIOS):
        systematic_mv = rng.normal(0.0, SIGMA_SYSTEMATIC_MV)
        temp_c = rng.uniform(*TEMP_RANGE_C)
        vdd = rng.uniform(*VDD_RANGE_V)
        aging_years = rng.uniform(*AGING_YEARS_RANGE)
        aging_drift_mv = 1.97 * (aging_years ** 0.3) if aging_years > 0 else 0.0

        # Balanced words guarantee 8 pilot zeros, 8 pilot ones and 16 payload bits.
        bits = np.concatenate((np.zeros(BITS_PER_SCENARIO // 2, dtype=int),
                               np.ones(BITS_PER_SCENARIO // 2, dtype=int)))
        rng.shuffle(bits)
        pilot = np.zeros(BITS_PER_SCENARIO, dtype=bool)
        for value in (0, 1):
            idx = np.flatnonzero(bits == value)[:N_PILOTS_PER_VALUE]
            pilot[idx] = True

        conditions.append((temp_c, vdd, aging_years, aging_drift_mv, systematic_mv))
        for bit_pos, bit_value in enumerate(bits):
            base_dvth_mv = DVTH_BIT1_MV if bit_value else DVTH_BIT0_MV
            target_dvth_mv = base_dvth_mv + aging_drift_mv
            pair_ratios = []
            for _ in range(K_PAIRS):
                ref_vth = (VTH0_REF_NOMINAL + systematic_mv / 1000.0
                           + rng.normal(0.0, SIGMA_LOCAL_MV) / 1000.0)
                target_vth = (VTH0_REF_NOMINAL + target_dvth_mv / 1000.0
                              + systematic_mv / 1000.0
                              + rng.normal(0.0, SIGMA_LOCAL_MV) / 1000.0)
                i_ref, i_target = run_trial(ref_vth, target_vth, temp_c, vdd)
                i_ref *= 1.0 + rng.normal(0.0, MEAS_NOISE_REL_STD)
                i_target *= 1.0 + rng.normal(0.0, MEAS_NOISE_REL_STD)
                if i_ref <= 0 or i_target <= 0:
                    raise RuntimeError("Measurement noise produced a non-positive current.")
                pair_ratios.append(i_target / i_ref)
            records.append((scenario, bit_pos, int(bit_value), float(np.mean(pair_ratios)),
                            bool(pilot[bit_pos])))

        if (scenario + 1) % 5 == 0:
            print(f"Completed {scenario + 1}/{N_SCENARIOS} scenarios", flush=True)

    df = pd.DataFrame(records, columns=[
        "scenario", "bit_position", "bit", "ratio", "is_pilot"
    ])
    # CSV schema is directly accepted by upgrades.tattoo_threshold.
    df[["scenario", "bit", "ratio", "is_pilot"]].to_csv(
        "phase_compound_variation_pilot_bits.csv", index=False
    )
    np.savez(
        "phase_compound_variation_pilot_bits.npz",
        scenario=df.scenario.to_numpy(dtype=int),
        bit_position=df.bit_position.to_numpy(dtype=int),
        bit_value=df.bit.to_numpy(dtype=int),
        ratio=df.ratio.to_numpy(dtype=float),
        is_pilot=df.is_pilot.to_numpy(dtype=bool),
        conditions=np.asarray(conditions, dtype=float),
        n_scenarios=N_SCENARIOS,
        bits_per_scenario=BITS_PER_SCENARIO,
        k_pairs=K_PAIRS,
        sigma_local_mv=SIGMA_LOCAL_MV,
        sigma_systematic_mv=SIGMA_SYSTEMATIC_MV,
        measurement_noise_rel_std=MEAS_NOISE_REL_STD,
        seed=SEED,
    )
    print("\nSaved phase_compound_variation_pilot_bits.csv and .npz")
    print(f"Rows: {len(df)} | pilots: {int(df.is_pilot.sum())} | payload: {int((~df.is_pilot).sum())}")
    print("Pilot counts per scenario (columns: programmed bit 0, bit 1):")
    print(df.pivot_table(index="scenario", columns="bit", values="is_pilot", aggfunc="sum").to_string())
    print("\nNext: python3 -m upgrades.tattoo_threshold phase_compound_variation_pilot_bits.csv")


if __name__ == "__main__":
    main()
