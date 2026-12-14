def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    p = parameters
    vgs = np.abs(gate_voltage_abs)
    vds = np.clip(np.abs(drain_voltage_abs), 1e-6, None)
    vov = np.maximum(vgs - p[0], 1e-4)
    log_vov = np.log10(vov)
    log_vds = np.log10(vds)
    # Subthreshold: exponential ramp blended into above-threshold
    sub_w = 1.0 / (1.0 + np.exp((vgs - p[1]) * p[2]))
    log_id_sub = p[3] + p[4] * vgs
    # Saturation branch: cubic in log10(VOV)
    log_id_sat = p[5] + p[6] * log_vov + p[7] * log_vov**2 + p[8] * log_vov**3
    # Linear branch: polynomial in log10(VOV) and log10(VDS)
    log_id_lin = p[9] + p[10] * log_vov + p[11] * log_vds + p[5] * log_vov * log_vds * 0.0
    # Above-threshold blend
    at = 1.0 - sub_w
    vdsat = np.clip(p[2] * vov * 0.5 + p[1] * 0.3, 1e-6, None)
    r = np.clip(vds / vdsat, 0.0, 1.0)
    w = r ** 2.0
    log_id_at = w * log_id_sat + (1.0 - w) * log_id_lin
    return sub_w * log_id_sub + at * log_id_at

