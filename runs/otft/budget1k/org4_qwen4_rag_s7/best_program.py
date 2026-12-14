def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    Vg, Vd = np.asarray(gate_voltage_abs, dtype=float), np.asarray(drain_voltage_abs, dtype=float)
    p = np.asarray(parameters, dtype=float)
    log_mu0, Vt, n, delta, gamma, alpha, beta, log0, sub_slope, S, eps, eta = p[:12]
    Vg_eff = np.maximum(Vg - Vt, 1e-12)
    Vd_sat = np.maximum(alpha * Vg_eff, 1e-6)
    ratio = np.minimum(Vd / Vd_sat, 1.0)
    smooth = ratio ** beta / (1.0 + ratio ** beta)
    logID_lin = log_mu0 + n * np.log10(Vg_eff) + delta * np.log10(np.maximum(Vd, 1e-12))
    # Saturation: CLM via (1 + lambda*Vd) added in log-space to avoid eta*log(1+Vd/Vsat)
    logID_sat = log_mu0 + n * np.log10(Vg_eff) + gamma * np.log10(Vd_sat)
    lam = np.exp(eta)  # lambda > 0
    logID_sat += np.log10(1.0 + lam * Vd)
    logID_above = (1.0 - smooth) * logID_lin + smooth * logID_sat
    Vt_eff = Vt - eps * Vd
    logID_sub = log0 + sub_slope * (Vg - Vt_eff)
    w = Vg_eff / (Vg_eff + S)
    logID = w * logID_above + (1.0 - w) * logID_sub
    return logID

