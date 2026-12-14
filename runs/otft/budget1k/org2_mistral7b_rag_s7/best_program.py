def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of `equation_v1`."""
    
    # Combine gate and drain terms with activation energy and temperature dependency
    activation_term = np.exp(-parameters[3] / (np.exp(parameters[4]) + parameters[5] * drain_voltage_abs))
    
    # Linear terms for gate and drain voltages, with mobility scaling factors
    gate_linear_term = parameters[0] + parameters[1] * gate_voltage_abs
    drain_linear_term = parameters[2] * drain_voltage_abs
    
    # Add a quadratic term for the gate voltage to account for nonlinearity (Reference [R3])
    gate_quadratic_term = parameters[6] * gate_voltage_abs**2
    
    # Add a term for the mobility-voltage saturation effect
    mobility_saturation_term = parameters[7] * np.exp(-parameters[8] * gate_voltage_abs)
    
    # Add a term for the mobility-drain voltage saturation effect
    mobility_drain_saturation_term = parameters[9] * np.exp(-parameters[10] * drain_voltage_abs)
    
    # Add a term for mobility-voltage saturation effect on linear term
    mobility_saturation_linear_term = parameters[11] * mobility_saturation_term * gate_linear_term
    
    # Combine the terms
    linear_term = gate_linear_term + gate_quadratic_term + mobility_saturation_linear_term + drain_linear_term
    
    return linear_term * activation_term * mobility_drain_saturation_term

