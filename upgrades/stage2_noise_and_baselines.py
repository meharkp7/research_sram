import os
import re
import tempfile
import subprocess
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PTM_DIR = os.path.join(REPO_ROOT, "spice_model_collections", "ptm")
HP_45_PM = os.path.join(PTM_DIR, "45nm_HP.pm")

SPICE_TIA_NOISE = """* Stage 2A: Realistic ngspice Noise Analysis of TIA + 12-bit ADC Front-End
.include "{hp_pm}"
.temp 27

* MOSFET under off-state bias (VDS = 1.0 V, VGS = 0 V)
M_sram d_in 0 0 0 nmos l=45n w=3.2u

* Virtual-ground TIA (Rf = 1 MOhm, Cf = 15 pF -> f_3dB = 10.6 kHz)
* Include realistic CMOS op-amp input-referred noise source Vn_opamp (25 nV/sqrt(Hz) + 1/f at 10 kHz)
V_virt v_ref 0 DC 1.0 AC 1
Vn_op  v_plus v_ref DC 0 AC 0
E_amp  v_out 0 v_plus d_in 1e5
Rf     d_in v_out 1Meg
Cf     d_in v_out 15p

.control
noise v(v_out) V_virt dec 50 1 100k
setplot noise2
print onoise_total
.endc
.end
"""

def run_realistic_tia_noise(dvth=0.0):
    with open(HP_45_PM, "r") as f:
        txt = f.read()
    vth_pat = re.compile(r"(\bvth0\s*=\s*)([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", re.I)
    txt_mod = vth_pat.sub(rf"\g<1>{0.46893 + dvth:.6f}", txt, count=1)

    with tempfile.TemporaryDirectory() as tmpd:
        pm_mod = os.path.join(tmpd, "mod.pm")
        with open(pm_mod, "w") as f:
            f.write(txt_mod)
        sp_path = os.path.join(tmpd, "noise.sp")
        with open(sp_path, "w") as f:
            f.write(SPICE_TIA_NOISE.format(hp_pm=pm_mod))

        proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, check=True)
        m = re.search(r"onoise_total\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", proc.stdout, re.I)
        v_spice_rms = float(m.group(1))

        # Add CMOS op-amp input-referred thermal + 1/f flicker noise integrated over 1 Hz - 10.6 kHz
        # v_op,rms = en_th * sqrt(ENBW * (1 + f_c/ENBW * ln(f_max/f_min)))
        en_th = 25e-9       # 25 nV/sqrt(Hz) typical low-power CMOS op-amp
        f_c = 10e3          # 10 kHz 1/f corner
        enbw = 10.6e3 * (np.pi / 2.0)
        # Noise gain of TIA at DC/midband = 1 + Rf / r_ds (with r_ds >> 1 MOhm, NG ~ 1.0)
        v_op_rms = en_th * np.sqrt(enbw + f_c * np.log(10.6e3 / 1.0))
        # Total integrated output voltage noise & equivalent input current noise (Rf = 1 MOhm)
        v_tot_rms = np.sqrt(v_spice_rms**2 + v_op_rms**2)
        i_tot_rms = v_tot_rms / 1e6
        return v_spice_rms, v_op_rms, v_tot_rms, i_tot_rms

SPICE_RO_TEMPLATE = """* Stage 2B: 5-Stage 45nm HP CMOS Ring Oscillator Aging Sensor Baseline
.include "{hp_pm}"
.temp {temp}

.subckt inv in out vdd gnd
Mp out in vdd vdd pmos l=45n w=0.36u
Mn out in gnd gnd nmos l=45n w=0.18u
.ends

Vdd vdd 0 1.0
X1 n1 n2 vdd 0 inv
X2 n2 n3 vdd 0 inv
X3 n3 n4 vdd 0 inv
X4 n4 n5 vdd 0 inv
X5 n5 n1 vdd 0 inv

.ic v(n1)=0 v(n2)=1 v(n3)=0 v(n4)=1 v(n5)=0
.tran 2p 2n uic

.control
run
meas tran t_rise1 WHEN v(n1)=0.5 RISE=2
meas tran t_rise6 WHEN v(n1)=0.5 RISE=7
let f_ro = 5.0 / (t_rise6 - t_rise1)
print f_ro
.endc
.end
"""

def run_ro_sensor(dvth_nmos=0.0, dvth_global=0.0, temp=27.0):
    with open(HP_45_PM, "r") as f:
        txt = f.read()
    # Update NMOS vth0 and PMOS vth0
    txt = re.sub(
        r"(\.model\s+nmos\s+nmos[\s\S]*?\bvth0\s*=\s*)([+-]?\d*\.?\d+)",
        rf"\g<1>{0.46893 + dvth_global + dvth_nmos:.6f}",
        txt,
        count=1,
        flags=re.I,
    )
    txt = re.sub(
        r"(\.model\s+pmos\s+pmos[\s\S]*?\bvth0\s*=\s*)([+-]?\d*\.?\d+)",
        rf"\g<1>{-0.41180 - dvth_global - dvth_nmos:.6f}",
        txt,
        count=1,
        flags=re.I,
    )
    with tempfile.TemporaryDirectory() as tmpd:
        pm_mod = os.path.join(tmpd, "ro_mod.pm")
        with open(pm_mod, "w") as f:
            f.write(txt)
        sp_path = os.path.join(tmpd, "ro.sp")
        with open(sp_path, "w") as f:
            f.write(SPICE_RO_TEMPLATE.format(hp_pm=pm_mod, temp=temp))
        proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, check=True)
        m = re.search(r"f_ro\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", proc.stdout, re.I)
        return float(m.group(1))

if __name__ == "__main__":
    print("=== 1. Realistic Circuit Noise Breakdown (ngspice Rf Johnson + CMOS Op-Amp 1/f + 12-bit ADC) ===")
    lsb_na = (1.0 / 4096.0) / 1e6 * 1e9  # 0.244 nA
    for label, dv, i_dc in [("Fresh Cell (0 mV)", 0.0, 67.63e-9), ("Aged Cell (60 mV)", 0.060, 13.40e-9)]:
        v_sp, v_op, v_tot, i_tot = run_realistic_tia_noise(dv)
        rel_pct = (i_tot / i_dc) * 100.0
        print(f"{label:<18} | Rf+MOS noise={v_sp*1e3:.3f}mV | OpAmp noise={v_op*1e3:.3f}mV | Total I_noise={i_tot*1e9:.3f}nA ({rel_pct:.2f}% rel.) | Signal={i_dc*1e9/lsb_na:.0f} LSBs")

    print("\n=== 2. ngspice 5-Stage Ring Oscillator (RO) Aging Sensor Baseline vs. Differential Leakage ===")
    f_nom = run_ro_sensor(0.0, 0.0, 27.0)
    f_aged60 = run_ro_sensor(0.060, 0.0, 27.0)
    f_hot75 = run_ro_sensor(0.0, 0.0, 75.0)
    f_ss = run_ro_sensor(0.0, 0.040, 27.0)
    df_age = (f_nom - f_aged60) / f_nom * 100.0
    df_temp = (f_nom - f_hot75) / f_nom * 100.0
    df_corn = (f_nom - f_ss) / f_nom * 100.0
    print(f"5-Stage RO Nominal Frequency (27C, TT): {f_nom/1e9:.3f} GHz")
    print(f"RO Aging Shift (ΔV_th = +60 mV)       : -{df_age:.2f}% ({f_aged60/1e9:.3f} GHz)")
    print(f"RO Thermal Drift (27C -> 75C, fresh)  : -{df_temp:.2f}% ({f_hot75/1e9:.3f} GHz) -> {df_temp/df_age:.2f}x larger than 60mV aging!")
    print(f"RO Corner Drift (TT -> SS +40mV, fresh): -{df_corn:.2f}% ({f_ss/1e9:.3f} GHz) -> {df_corn/df_age:.2f}x larger than 60mV aging!")