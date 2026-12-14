def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of `equation_v1`."""
    Vg, Vd, p = np.abs(gate_voltage_abs), np.abs(drain_voltage_abs), parameters
    eps = 1e-12
    Vth = p[0]
    Vov = Vg - Vth  # signed overdrive for p-channel (positive when on)
    # Smooth overdrive magnitude
    od = 0.5 * (Vov + np.sqrt(Vov**2 + p[1]**2))
    # Pinch-off and drain saturation factor
    Vd_sat = od
    x = np.clip(Vd / (Vd_sat + eps), 0.0, 1.0)
    # Linear and saturation drain factors
    lin_factor = 2.0 * x - x**2
    sat_factor = np.ones_like(x)
    # Smooth blend near saturation (Vd ≈ Vov)
    blend_sat = 1.0 / (1.0 + np.exp(-p[7] * (Vd - Vd_sat)))
    drain_factor = lin_factor * (1.0 - blend_sat) + sat_factor * blend_sat
    # Log current: threshold voltage + gate overdrive + drain modulation
    log_id = p[2] + p[3] * np.log10(od + eps) + p[4] * od + p[5] * np.log10(drain_factor + eps)
    # Subthreshold exponential tail
    log_id_sub = p[6] * Vg + p[8] * Vd + p[9]
    # Blend above/below threshold
    w = 1.0 / (1.0 + np.exp(-p[10] * (Vov - p[11])))
    return w * log_id + (1.0 - w) * log_id_sub

