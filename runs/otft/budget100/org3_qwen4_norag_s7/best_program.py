def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """OTFT p-channel model: saturation above pinch-off, linear below."""
    Vt = np.abs(parameters[0])
    mu = np.abs(parameters[1])
    WoverL = np.abs(parameters[2])
    Cox = np.abs(parameters[3])
    Vth_eff = np.maximum(gate_voltage_abs - Vt, 0.0)
    Vds_sat = np.minimum(Vth_eff, drain_voltage_abs)
    ID = 0.5 * mu * Cox * WoverL * Vth_eff**2 * (1.0 + parameters[4] * Vds_sat)
    ID = np.maximum(ID, 1e-20)
    return np.log10(ID) + parameters[5]

