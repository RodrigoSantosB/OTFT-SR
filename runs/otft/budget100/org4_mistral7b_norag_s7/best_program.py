def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of `equation_v2` with added cubic terms and interaction terms."""
    
    g = gate_voltage_abs
    d = drain_voltage_abs
    
    # Linear terms
    linear = parameters[0] + parameters[1] * g + parameters[2] * d
    
    # Quadratic terms
    quad_g = parameters[3] * g**2 + parameters[4] * g**3
    quad_d = parameters[5] * d**2 + parameters[6] * d**3
    
    # Interaction terms
    interaction = parameters[7] * g * d + parameters[8] * g**2 * d + parameters[9] * g * d**2
    
    return linear + quad_g + quad_d - interaction

