def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    gate_voltage_abs[gate_voltage_abs == 0] = 1e-10
    drain_voltage_abs[drain_voltage_abs == 0] = 1e-10
    
    gate_term = parameters[0] * np.exp(-parameters[1] * gate_voltage_abs)
    drain_term = parameters[2] * np.exp(-parameters[3] * drain_voltage_abs)
    product_term = gate_term + drain_term
    
    # Improve numerical stability by using a hyperbolic tangent function
    product_term = np.tanh(product_term)
    
    quadratic_term = parameters[4] * gate_voltage_abs**2 + parameters[5] * drain_voltage_abs**2
    
    # Return empirical bivariate equation
    return parameters[6] + parameters[7] * gate_voltage_abs + parameters[8] * drain_voltage_abs + parameters[9] * product_term + parameters[10] * quadratic_term

