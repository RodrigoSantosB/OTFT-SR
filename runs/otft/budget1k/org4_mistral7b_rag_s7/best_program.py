def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of equation_v2 with logarithmic term for gate voltage and higher-order term for drain voltage."""
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12 = parameters
    log_gate = np.log(gate_voltage_abs + 1)
    log_drain = np.log(drain_voltage_abs + 1)
    return a1 + a2 * gate_voltage_abs**2 + a3 * gate_voltage_abs * log_gate + a4 * log_gate**2 + a5 * log_drain + a6 * log_drain**2 + a7 * gate_voltage_abs * log_drain + a8 * log_drain**3 + a9 * gate_voltage_abs * log_drain**2 + a10 * gate_voltage_abs**2 * log_drain**2 + a11 * gate_voltage_abs * log_drain**4 + a12 * log_gate * log_drain**4

