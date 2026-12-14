def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Empirical bivariate equation for log10(|ID|/A)."""
    
    linear = parameters[0] + parameters[1] * gate_voltage_abs + parameters[2] * drain_voltage_abs + parameters[3] * gate_voltage_abs ** 2 + parameters[4] * drain_voltage_abs ** 2
    interaction = parameters[5] * (gate_voltage_abs * drain_voltage_abs) ** parameters[6] * gate_voltage_abs ** parameters[7]
    
    # Non-linear term based on [R1] and [R3]
    non_linear = parameters[8] * np.exp(-parameters[9] * gate_voltage_abs) + parameters[10] * np.exp(-parameters[11] * drain_voltage_abs)
    
    return linear + interaction + non_linear

