def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Improved version of `equation_v1`."""
    
    mobility = parameters[0] * np.exp(-parameters[1] * gate_voltage_abs) * (gate_voltage_abs + parameters[2]) ** parameters[3]
    
    # Frequency-dependent complex conductivity (R4)
    frequency = 2 * np.pi * drain_voltage_abs
    complex_conductivity = parameters[4] + parameters[5] * frequency + parameters[6] * frequency**2
    
    # Extract real part of the complex conductivity
    conductance = np.real(complex_conductivity)
    
    # Account for hopping between localized states (R1)
    conductance *= parameters[7] * np.exp(-parameters[8] * drain_voltage_abs)
    
    # Power-law density dependence (R2)
    density = gate_voltage_abs ** 2
    conductance *= density ** parameters[9]
    
    # Adjusting the mobility based on the power-law density dependence
    mobility *= density**parameters[10]
    
    return np.log10(mobility * conductance) + parameters[11]

