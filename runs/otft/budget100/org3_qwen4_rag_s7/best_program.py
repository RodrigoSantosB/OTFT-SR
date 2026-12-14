def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Compact bivariate model for log10(|ID|/A) compatible with transfer and output curves."""
    VT = parameters[0]
    log_mu0 = parameters[1]  # log10 mobility prefactor
    W_L = parameters[2]      # log10(W/L)
    n = parameters[3]        # gate-voltage stretch exponent
    m = parameters[4]        # drain-voltage stretch exponent
    alpha = parameters[5]    # subthreshold log-slope
    Vt0 = parameters[6]      # subthreshold reference voltage
    V0 = parameters[7]       # linear/saturation transition scale
    
    eps = 1e-12
    Vg_eff = np.maximum(gate_voltage_abs - VT, eps)
    Vd = np.maximum(drain_voltage_abs, eps)
    
    # Smoothly interpolated drain dependence (linear -> saturated)
    f_d = Vd / (Vd + V0 * np.ones_like(Vd))
    
    # Log-domain: linear regime term + subthreshold floor
    log_id_on = log_mu0 + W_L + n * np.log10(Vg_eff) + m * np.log10(f_d)
    log_id_off = alpha * (gate_voltage_abs - Vt0)
    
    return np.maximum(log_id_on, log_id_off)

