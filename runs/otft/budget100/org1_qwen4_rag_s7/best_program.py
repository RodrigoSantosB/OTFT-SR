def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    p = parameters
    Vg, Vd = np.abs(gate_voltage_abs), np.abs(drain_voltage_abs)
    Vov = np.maximum(Vg - np.abs(p[0]), 0.0)
    Vk = np.exp(p[10])
    Vd_eff = Vd / (1.0 + (Vd / Vk) ** 2)
    Vd_sat = np.minimum(Vd, Vov)
    knee = 0.5 * (1.0 + np.tanh(p[3] * (Vd - Vov)))
    log_id = p[1] + p[2] * Vov + p[4] * Vov ** 2
    log_id += p[5] * np.log1p(Vov) + p[6] * Vd_sat
    log_id += p[7] * Vd_eff + p[8] * Vd * knee
    log_id += p[9] * Vg * Vd + p[11] * Vg * Vd_eff
    return log_id

