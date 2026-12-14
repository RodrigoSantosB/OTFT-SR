def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    p = parameters
    Vg = gate_voltage_abs
    Vd = drain_voltage_abs
    Vd_c = Vd / (1.0 + np.abs(p[3]) * Vd)
    gate = p[0] + p[1] * Vg + p[2] * Vg**2
    drain = p[4] * Vd_c + p[5] * np.tanh(p[6] * Vd_c)
    overdrive = np.abs(Vg - p[7])
    cross = p[8] * overdrive * Vd_c / (1.0 + np.abs(p[9]) * overdrive * Vd_c)
    gd = p[10] * np.log1p(Vd_c) * Vg
    # Subthreshold exponential contribution (p-channel)
    sub = p[11] * np.exp(-np.abs(Vg - p[7]) / np.exp(np.clip(np.abs(p[2]), 0.1, 5.0)))
    return gate + drain + cross + gd + sub

