"""
Parses an LTspice .log file from the voltage/DIBL test
(.step param vdd_now list 1.4 1.6 1.8 2.0 2.2, nested with .step param run 1 100 1)
and checks whether the ratio metric (Itarget/Iref) cancels voltage-induced (DIBL) noise
the same way it cancelled temperature in Phase 3.

Usage:
    python3 voltage_dibl_analysis.py voltage_dibl_log.txt
"""

import sys
import numpy as np
import re

def parse_measurement_block(lines, start_idx):
    """Extract the numeric values from a 'Measurement: <label>' block."""
    values = []
    i = start_idx
    # skip header lines until we hit the column header row (starts with 'step')
    while i < len(lines) and not lines[i].strip().startswith("step"):
        i += 1
    i += 1  # move past header row
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("Measurement:"):
            break
        parts = line.split()
        if len(parts) >= 2:
            try:
                values.append(float(parts[1]))
            except ValueError:
                pass
        i += 1
    return values

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 voltage_dibl_analysis.py <logfile.txt>")
        sys.exit(1)

    with open(sys.argv[1]) as f:
        lines = f.readlines()

    iref_vals, itarget_vals = [], []
    for idx, line in enumerate(lines):
        if line.strip().startswith("Measurement: iref"):
            iref_vals = parse_measurement_block(lines, idx)
        if line.strip().startswith("Measurement: itarget"):
            itarget_vals = parse_measurement_block(lines, idx)

    if not iref_vals or not itarget_vals:
        print("Could not find both 'Measurement: iref' and 'Measurement: itarget' blocks in the file.")
        sys.exit(1)

    n_total = len(iref_vals)
    print(f"Parsed {n_total} iref values and {len(itarget_vals)} itarget values.\n")

    voltages = [1.4, 1.6, 1.8, 2.0, 2.2]  # adjust if your sweep list differs
    n_per_voltage = n_total // len(voltages)
    if n_total % len(voltages) != 0:
        print(f"WARNING: {n_total} total steps doesn't divide evenly into {len(voltages)} voltages "
              f"({n_per_voltage} each, remainder {n_total % len(voltages)}). Check your sweep list above.")

    iref_arr = np.array(iref_vals)
    itarget_arr = np.array(itarget_vals)
    ratio_arr = itarget_arr / iref_arr

    print(f"{'VDD (V)':>8} | {'Iref mean':>12} | {'Iref std':>10} | {'Itarget mean':>13} | {'Itarget std':>11} | {'Ratio mean':>10} | {'Ratio std':>9} | {'Ratio CV%':>9}")
    print("-" * 100)
    for i, v in enumerate(voltages):
        lo, hi = i * n_per_voltage, (i + 1) * n_per_voltage
        ir, it, ra = iref_arr[lo:hi], itarget_arr[lo:hi], ratio_arr[lo:hi]
        cv = ra.std() / ra.mean() * 100
        print(f"{v:>8.1f} | {ir.mean():>12.3e} | {ir.std():>10.3e} | {it.mean():>13.3e} | {it.std():>11.3e} | {ra.mean():>10.4f} | {ra.std():>9.4f} | {cv:>8.2f}%")

    print()
    overall_ratio_range = ratio_arr.max() - ratio_arr.min()
    raw_iref_range_pct = (iref_arr.max() - iref_arr.min()) / iref_arr.mean() * 100
    ratio_mean_by_voltage = [ratio_arr[i*n_per_voltage:(i+1)*n_per_voltage].mean() for i in range(len(voltages))]
    ratio_voltage_swing_pct = (max(ratio_mean_by_voltage) - min(ratio_mean_by_voltage)) / np.mean(ratio_mean_by_voltage) * 100

    print(f"Raw Iref varies by {raw_iref_range_pct:.1f}% across the full voltage sweep (this is the voltage/DIBL effect on absolute leakage).")
    print(f"Ratio mean varies by {ratio_voltage_swing_pct:.1f}% across the same voltage sweep.")
    print(f"\n-> If ratio_voltage_swing_pct is much smaller than raw_iref_range_pct, the ratio metric is")
    print(f"   substantially cancelling the voltage/DIBL effect, similar to what we found for temperature.")
    print(f"   If they're similar, the ratio is NOT cancelling voltage effects the way it did for temperature.")

if __name__ == "__main__":
    main()