def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Add interaction term for better fit."""
    interaction = parameters[7] * gate_voltage_abs * drain_voltage_abs
    return parameters[0] + parameters[1] * gate_voltage_abs + parameters[2] * drain_voltage_abs + parameters[3] * (gate_voltage_abs**2) + parameters[4] * (drain_voltage_abs**2) + parameters[5] * (gate_voltage_abs**3) + parameters[6] * (drain_voltage_abs**3) + interaction

