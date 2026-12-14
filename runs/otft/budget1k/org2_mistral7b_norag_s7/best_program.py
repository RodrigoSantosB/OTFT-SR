def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of `equation_v2` with logarithmic term and improved interaction term."""
    
    a = parameters[0]
    b = parameters[1]
    c = parameters[2]
    
    # Quadratic term for gate voltage
    d = parameters[3]
    e = parameters[4]
    
    # Quadratic term for drain voltage
    f = parameters[5]
    g = parameters[6]
    
    # Interaction term
    h = parameters[7] * gate_voltage_abs - parameters[8] * drain_voltage_abs
    
    # Logarithmic term
    i = parameters[9]
    
    # Combine all terms
    return a + b * gate_voltage_abs + c * drain_voltage_abs + d * (gate_voltage_abs**2) + e * (gate_voltage_abs**3) + f * (drain_voltage_abs**2) + g * (drain_voltage_abs**3) + h * np.log10(gate_voltage_abs) + i * np.log10(drain_voltage_abs)

