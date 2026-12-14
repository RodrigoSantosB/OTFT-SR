def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of `equation_v1`."""
    Vg = np.asarray(gate_voltage_abs, dtype=np.float64)
    Vd = np.asarray(drain_voltage_abs, dtype=np.float64)
    p = parameters
    g = np.log1p(np.exp(-np.abs(p[0]))) + np.maximum(p[0], 0.0)
    od = np.maximum(Vg - g, 0.0)
    lin = p[1] + p[2] * np.log1p(od) + p[7] * np.log1p(od) * np.log1p(od)
    # Drain-dependent channel conductance with overdrive modulation
    vd_eff = Vd * (1.0 + p[3] * np.log1p(od))
    vd_sat = Vd * (1.0 + p[8] * np.log1p(od))
    # Saturation envelope via softplus blend (linear vs saturated regimes)
    blend = p[9] * np.log1p(vd_sat) - p[4] * np.log1p(vd_eff)
    sat = np.exp(blend) / (1.0 + np.exp(blend))
    # Drain-voltage term: log1p of saturation-weighted effective Vd
    vd_term = p[5] * np.log1p(sat * np.minimum(vd_eff, p[6]))
    # Quadratic Vd correction in saturated regime
    vd_quad = p[10] * sat * np.minimum(vd_eff, p[6]) * np.minimum(vd_eff, p[6])
    return lin + vd_term + vd_quad

