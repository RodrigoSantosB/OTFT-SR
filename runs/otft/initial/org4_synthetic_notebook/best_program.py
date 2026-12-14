def equation(gate_voltage_abs: np.ndarray, drain_voltage_abs: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Modelo empírico bivariado para log10(|ID|/A)."""
    """Further improved version of the function that includes a cubic term for drain_voltage_abs and a quadratic term for gate_voltage_abs."""
    return (
        parameters[0]
        + parameters[1] * gate_voltage_abs
        + parameters[2] * gate_voltage_abs**2
        + parameters[3] * drain_voltage_abs
        + parameters[4] * drain_voltage_abs**2
        + parameters[5] * drain_voltage_abs**3
    )

