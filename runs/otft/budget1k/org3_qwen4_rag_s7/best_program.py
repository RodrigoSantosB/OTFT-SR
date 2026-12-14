def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    Vg = np.asarray(gate_voltage_abs, dtype=float)
    Vd = np.asarray(drain_voltage_abs, dtype=float)
    p = parameters
    # Smooth transition weight: saturation when Vd > Vd_sat(Vg)
    Vo = np.maximum(Vg - p[0], 1e-6)
    w = 1.0 / (1.0 + np.exp(-p[1] * (Vd / (p[2] * Vo + 1e-6) - 1.0)))
    # Linear regime: ID ~ (Vg-Vth)*Vd with power-law corrections
    log_lin = p[3] + p[4] * np.log(Vo) + p[5] * np.log(Vd) + p[6] * Vo
    # Saturation regime: ID ~ (Vg-Vth)^alpha with weak Vd dependence
    log_sat = p[7] + p[8] * np.log(Vo) + p[9] * np.log(Vo) * np.log(Vo) + p[10] * np.log(Vd)
    # Blend in log-space, convert to log10
    log_ID = np.exp(w * log_sat + (1.0 - w) * log_lin)
    return np.log10(np.maximum(log_ID, 1e-15)) + p[11]

