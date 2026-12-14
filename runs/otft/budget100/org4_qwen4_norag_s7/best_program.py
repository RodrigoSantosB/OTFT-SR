def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Physically motivated OTFT model with temperature-like mobility correction and smooth transition."""
    Vg = np.abs(gate_voltage_abs)
    Vd = np.abs(drain_voltage_abs)
    p = parameters
    Veff = np.maximum(Vg - p[0], 0.0)
    # Linear regime with drain bias dependence and contact resistance correction
    linear_log = p[1] + np.log10(Veff + 1e-12) + p[2] * np.log10(Vd + 1e-12) + p[3] * Veff + p[10] * Vd
    # Saturation voltage: Vsat grows with overdrive
    Vsat = np.maximum(p[4] + p[5] * Veff, 1e-6)
    # Saturation regime with power-law and exponential tail
    sat_log = p[1] + p[6] * np.log10(Veff + 1e-12) + p[7] * Veff + p[8] * Veff**2 + p[11] * np.sqrt(Veff)
    # Soft interpolation with mobility degradation factor
    alpha = 0.5 * (1.0 + np.tanh((Vd - Vsat) / np.maximum(p[9] * (Vd + Vsat) + 1e-6, 1e-6)))
    log_current = (1.0 - alpha) * linear_log + alpha * sat_log
    return log_current

