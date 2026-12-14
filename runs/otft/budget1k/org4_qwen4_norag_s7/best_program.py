def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    p = parameters
    vgs, vds = gate_voltage_abs, drain_voltage_abs
    vth = p[0]
    vo = np.maximum(vgs - vth, 0.0)
    # Moses-model drain conductance factor
    alpha = vds / (vds + np.abs(p[1]) * vo + 1e-6)
    vds_eff = vo * alpha + np.abs(p[2]) * np.log1p(vds)
    # Quadratic power-law transfer characteristics
    log_id = p[3] + p[4] * np.log1p(vo) + p[5] * np.log1p(vo) ** 2
    # Drain-side: log-linear + linear saturation correction
    log_id += p[6] * np.log1p(vds_eff) + p[7] * vds_eff
    # DIBL / contact-resistance cross-terms with smooth tanh saturation
    log_id += p[8] * vo * np.tanh(vds) + p[9] * vo * np.log1p(vds) + p[10] * vds
    # Subthreshold softplus tail
    s = np.clip((vgs - vth) / (np.abs(p[11]) + 1e-6), -50.0, 50.0)
    log_id += np.log1p(np.exp(-np.abs(s))) + np.maximum(s, 0.0)
    return log_id

