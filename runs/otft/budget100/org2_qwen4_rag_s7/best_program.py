def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    Vg = np.asarray(gate_voltage_abs, dtype=float)
    Vd = np.asarray(drain_voltage_abs, dtype=float)
    p = parameters
    # Linear regime: ID proportional to Vg * Vd (MOSFET-like)
    # Saturation regime: ID proportional to Vg^2
    # Smooth interpolation via softplus-like blending
    Vsat = np.abs(p[0]) + 1e-12
    lin_factor = Vd / (Vd + p[1] * Vd + 1e-12)  # placeholder
    # Compact model: log10(|ID|) = c0 + c1*Vg + c2*Vg^2 + c3*Vd + c4*Vd^2 + c5*Vg*Vd
    # plus higher-order corrections
    log_id = (
        p[0]
        + p[1] * Vg
        + p[2] * Vg**2
        + p[3] * Vd
        + p[4] * Vd**2
        + p[5] * Vg * Vd
        + p[6] * Vg**3
        + p[7] * Vg**2 * Vd
        + p[8] * Vg * Vd**2
        + p[9] * Vd**3
        + p[10] * np.log1p(Vd)
        + p[11] * np.log1p(Vg)
    )
    return log_id

