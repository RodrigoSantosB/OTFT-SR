def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    p = parameters
    vgs = np.abs(gate_voltage_abs)
    vds = np.abs(drain_voltage_abs)
    vth = p[0]
    ve = np.maximum(vgs - vth, 0.0)
    vdsat = np.maximum(p[1] + p[2] * ve, 1e-6)
    r = np.minimum(vds / vdsat, 1e6)
    # Smooth transition weight (logistic in log-ratio)
    w = 1.0 / (1.0 + (p[11] * r) ** (-2.0))
    # Saturation branch
    sat = p[3] + p[4] * np.log1p(ve) + p[5] * ve + p[6] * np.log1p(vds)
    # Ohmic / linear branch
    ohm = p[7] + p[8] * vgs + p[9] * vds + p[10] * np.log1p(vds)
    blend = w * sat + (1.0 - w) * ohm
    # Subthreshold smoothing near threshold
    sub = p[3] * np.log1p(np.exp(-np.abs(p[2]) * (ve - 0.05)))
    return blend + sub

