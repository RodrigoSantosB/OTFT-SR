def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of `equation_v2`."""
    
    return parameters[0] + parameters[1] * gate_voltage_abs + parameters[2] * drain_voltage_abs +\
           parameters[3] * gate_voltage_abs * drain_voltage_abs + parameters[4] * gate_voltage_abs**2 + parameters[5] * drain_voltage_abs**2 +\
           parameters[6] * gate_voltage_abs * drain_voltage_abs**2 + parameters[7] * gate_voltage_abs**3 + parameters[8] * drain_voltage_abs**3 +\
           parameters[9] * gate_voltage_abs**2 * drain_voltage_abs + parameters[10] * gate_voltage_abs * np.sqrt(drain_voltage_abs) + parameters[11] * drain_voltage_abs * np.sqrt(gate_voltage_abs)

