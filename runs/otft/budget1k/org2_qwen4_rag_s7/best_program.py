def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    p = parameters
    vgs = np.abs(gate_voltage_abs)
    vds = np.abs(drain_voltage_abs)
    s = abs(p[0]) + 1e-12
    Vt = p[1]
    gamma = abs(p[2])
    # DIBL-modified effective gate overdrive
    Veff_d = np.log1p(np.exp(np.clip((vgs - Vt - gamma * vds) / s, -50, 50))) * s
    Veff = np.log1p(np.exp(np.clip((vgs - Vt) / s, -50, 50))) * s
    # Drain saturation factor with exponent and offset
    Vsat = abs(p[3]) * np.sqrt(Veff + 1e-30) + abs(p[4]) + 1e-12
    n = abs(p[5]) + 0.5
    sat = vds ** n / (vds ** n + Vsat ** n + 1e-30)
    # Log-domain current with mobility degradation
    log_Veff = np.log10(np.maximum(Veff_d, 1e-30))
    log_sat = np.log10(np.maximum(sat, 1e-30))
    log_I = p[6] + p[7] * log_Veff + p[8] * log_sat
    log_I -= abs(p[9]) * log_Veff / (1.0 + abs(p[10]) * Veff_d)
    # Subthreshold tail with DIBL
    sub = np.maximum(Vt - vgs + gamma * vds, 0.0)
    log_I += p[11] * sub
    return log_I

