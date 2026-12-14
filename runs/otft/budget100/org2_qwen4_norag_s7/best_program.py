def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    p = parameters
    Vg, Vd = np.abs(gate_voltage_abs), np.abs(drain_voltage_abs)
    Vt = np.exp(p[8])
    n = np.exp(p[9])
    Vd_eff = Vd / (1.0 + (Vd / Vt)**n)**(1.0 / n)
    overdrive = np.maximum(Vg - p[0], 0.0)
    sat = 1.0 / (1.0 + np.exp(-p[1] * (Vd_eff - p[2])))
    log_id = p[3] + p[4] * overdrive + p[5] * overdrive**2 + p[6] * np.log1p(overdrive)
    log_id += p[7] * Vg * Vd_eff * sat
    # Additive Vd dependence for subthreshold / leakage region
    log_id += p[10] * Vd / (1.0 + np.exp(-p[11] * (overdrive - Vt)))
    return log_id

