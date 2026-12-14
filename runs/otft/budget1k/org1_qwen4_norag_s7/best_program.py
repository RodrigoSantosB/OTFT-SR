def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    p = parameters
    vgs = np.clip(gate_voltage_abs, 0.0, None)
    vds = np.clip(drain_voltage_abs, 1e-6, None)
    od = np.maximum(vgs - p[0], 0.0)
    log_od = np.log10(od + 1e-8)
    log_vds = np.log10(vds)
    # Smooth saturation boundary with overdrive-dependent width
    v_sat = p[1] * od + p[2]
    width = np.abs(p[3] + p[4] * od) + 1e-6
    x = np.clip((vds - v_sat) / width, -50, 50)
    alpha = 0.5 * (1.0 + np.tanh(x))  # smooth 0→1 transition
    # Quadratic log-model in saturation
    log_sat = p[5] + p[6] * log_od + p[7] * log_od**2
    # Linear regime: quadratic in log_od + VDS conduction
    log_lin = p[8] + p[9] * log_od + p[10] * log_od**2 + p[11] * log_vds
    log_id = alpha * log_sat + (1.0 - alpha) * log_lin
    return log_id

