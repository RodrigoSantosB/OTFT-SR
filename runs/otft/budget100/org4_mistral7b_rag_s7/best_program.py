def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Empirical bivariate model for log10(|ID|/A)."""
    gate_voltage_squared = gate_voltage_abs**2
    drain_voltage_squared = drain_voltage_abs**2
    return parameters[0] + parameters[1] * gate_voltage_abs + parameters[2] * drain_voltage_abs + parameters[3] * gate_voltage_squared + parameters[4] * drain_voltage_squared + parameters[5] * gate_voltage_abs * drain_voltage_abs

