def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of `equation_v2`."""
    
    # Combine gate and drain voltages to form new variables
    x = gate_voltage_abs + drain_voltage_abs
    y = gate_voltage_abs - drain_voltage_abs
    
    # Power-law term for mobility dependence
    mobility_gate = parameters[0] * (gate_voltage_abs ** parameters[1])
    mobility_drain = parameters[2] * (drain_voltage_abs ** parameters[3])
    
    # Use the parameters to compute the model output
    return parameters[4] + parameters[5] * x + parameters[6] * y + parameters[7] * x**2 + parameters[8] * y**2 + parameters[9] * mobility_gate + parameters[10] * mobility_drain

