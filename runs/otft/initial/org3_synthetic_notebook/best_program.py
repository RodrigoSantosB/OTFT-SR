def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    return parameters[0] + parameters[1] * gate_voltage_abs + parameters[2] * drain_voltage_abs + parameters[3] * (gate_voltage_abs ** 2) + parameters[4] * (drain_voltage_abs ** 2) + parameters[5] * (gate_voltage_abs ** 3) + parameters[6] * (drain_voltage_abs ** 3) + parameters[7] * (gate_voltage_abs ** 2) * (drain_voltage_abs) + parameters[8] * (gate_voltage_abs) * (drain_voltage_abs ** 2) + parameters[9] * (gate_voltage_abs ** 3) * (drain_voltage_abs) + parameters[10] * (gate_voltage_abs) * (drain_voltage_abs ** 3) + parameters[11] * (gate_voltage_abs ** 2) * (drain_voltage_abs ** 2)

