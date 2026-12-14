def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    gate_voltage_abs[gate_voltage_abs == 0] = 1e-8
    drain_voltage_abs[drain_voltage_abs == 0] = 1e-8
    
    # Combine terms for a more compact and stable equation
    return parameters[0] + parameters[1] * gate_voltage_abs + parameters[2] * drain_voltage_abs +\
           parameters[3] * gate_voltage_abs * drain_voltage_abs +\
           parameters[4] * gate_voltage_abs * drain_voltage_abs**2 +\
           parameters[5] * gate_voltage_abs**2 * drain_voltage_abs +\
           parameters[6] * drain_voltage_abs**3 +\
           parameters[7] * gate_voltage_abs**2 +\
           parameters[8] * gate_voltage_abs**3 +\
           parameters[9] * drain_voltage_abs**2 +\
           parameters[10] * np.log(gate_voltage_abs) +\
           parameters[11] * np.log(drain_voltage_abs)

