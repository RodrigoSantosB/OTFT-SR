def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Empirical bivariate function for log10(|ID|/A) based on literature."""
    
    # Constants and parameters
    k_1, k_2, k_3, k_4, k_5 = parameters[0], parameters[1], parameters[2], parameters[3], parameters[4]
    k_6, k_7, k_8, k_9, k_10 = parameters[5], parameters[6], parameters[7], parameters[8], parameters[9]
    k_11, k_12 = parameters[10], parameters[11]
    
    # Calculate terms
    term_1 = k_1 * np.exp(-k_2 * (gate_voltage_abs - k_3))
    term_2 = k_4 * np.exp(-k_5 * drain_voltage_abs)
    term_3 = np.power(drain_voltage_abs, k_6)
    term_4 = np.power(gate_voltage_abs, k_7)
    term_5 = k_8 * np.exp(-k_9 * gate_voltage_abs)
    term_6 = k_10 * np.exp(-k_11 * drain_voltage_abs)
    
    # Combine terms and return result
    return k_12 * (term_1 + term_2 * term_3 + term_4 - term_5 - term_6)

