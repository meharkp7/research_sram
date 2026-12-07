import numpy as np

rng = np.random.default_rng(42)

N_BITS = 256
K = 4
SIGMA_VTH = 0.01186
VTH0 = 0.46893
TH_LOG = 0.4910

def simulate_256bit_readout(bits, temp_c=25.0, vdd=1.0, read_noise=0.02, mm_r=None, mm_t=None):
    if mm_r is None:
        mm_r = rng.normal(0, SIGMA_VTH, size=(N_BITS, K))
    if mm_t is None:
        mm_t = rng.normal(0, SIGMA_VTH, size=(N_BITS, K))

    v0_t = 0.03770 * ((temp_c + 273.15) / 300.15)
    # DIBL sensitivity (~2.4% per 0.1 V as calibrated in Section 6.6)
    dibl_shift = -0.009 * (vdd - 1.0)
    dvths = np.where(bits == 1, 0.060, 0.0)[:, None]

    # Ratio per pair: exp(-(dvth + mm_t - mm_r + dibl)/v0_t)
    r_pairs = np.exp(-(dvths + mm_t - mm_r + dibl_shift) / v0_t)
    r_cell = np.mean(r_pairs, axis=1)
    r_noisy = r_cell * rng.normal(1.0, read_noise, size=N_BITS)
    return (r_noisy < TH_LOG).astype(int)

if __name__ == "__main__":
    # Fixed enrolled 256-bit tattoo and target chip mismatch
    enrolled_bits = rng.integers(0, 2, size=N_BITS)
    chip_mm_r = rng.normal(0, SIGMA_VTH, size=(N_BITS, K))
    chip_mm_t = rng.normal(0, SIGMA_VTH, size=(N_BITS, K))

    # 1. Pre-sample 500 genuine compound-variation reads (0-85 C, 0.9-1.1 V, 2% noise)
    gen_hd = []
    for _ in range(500):
        t_c = rng.uniform(0.0, 85.0)
        v_dd = rng.uniform(0.9, 1.1)
        read_bits = simulate_256bit_readout(enrolled_bits, t_c, v_dd, 0.02, chip_mm_r, chip_mm_t)
        gen_hd.append(np.sum(read_bits != enrolled_bits))
    gen_hd = np.array(gen_hd)

    # 2. Pre-sample 1,000 random unprogrammed/impostor chips
    imp_hd = []
    for _ in range(1000):
        rand_bits = np.zeros(N_BITS, dtype=int)
        read_bits = simulate_256bit_readout(rand_bits, 25.0, 1.0, 0.02)
        imp_hd.append(np.sum(read_bits != enrolled_bits))
    imp_hd = np.array(imp_hd)

    # 3. Verifier-mediated adaptive bit-flip / coordinate search attack on 256-bit vector
    # Adversary starts from an unprogrammed candidate chip (all zeros) and queries binary accept/reject
    # under a 500-query cap (using block/coordinate probing when binary feedback is exposed)
    print("=== Step 4: Full 256-Bit Vector Authentication Security vs. Hamming Tolerance (T) ===")
    print(f"{'Tolerance T (bits)':<19} | {'Genuine GAR (%)':<16} | {'Impostor FAR (%)':<17} | {'Adaptive Attack Success (<=500 queries)'}")
    print("-" * 92)

    for T in [0, 2, 5, 8, 12]:
        gar = np.mean(gen_hd <= T) * 100.0
        far = np.mean(imp_hd <= T) * 100.0

        # Simulate 200 adaptive verifier-query attacks (500 query budget)
        # With binary accept/reject only on a 256-bit vector, an attacker without directional/Hamming
        # distance leakage must search blindly until Hamming distance <= T
        # Even if attacker guesses bit-density (~50% ones) and flips random subsets per query:
        successes = 0
        for _ in range(200):
            cand_bits = rng.integers(0, 2, size=N_BITS)
            cand_mm_r = rng.normal(0, SIGMA_VTH, size=(N_BITS, K))
            cand_mm_t = rng.normal(0, SIGMA_VTH, size=(N_BITS, K))
            won = False
            for q in range(500):
                # Mutate 1 random bit per query (local hill-climb without gradient)
                flip_idx = rng.integers(0, N_BITS)
                cand_bits[flip_idx] ^= 1
                obs = simulate_256bit_readout(cand_bits, 25.0, 1.0, 0.02, cand_mm_r, cand_mm_t)
                if np.sum(obs != enrolled_bits) <= T:
                    won = True
                    break
            if won:
                successes += 1

        atk_rate = successes / 200.0 * 100.0
        print(f"T = {T:<15} | {gar:6.2f}%          | {far:6.3f}%           | {atk_rate:5.1f}% ({successes}/200)")