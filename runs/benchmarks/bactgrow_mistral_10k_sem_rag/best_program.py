def equation(b: np.ndarray, s: np.ndarray, temp: np.ndarray, pH: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for bacterial growth rate

    Args:
        b: A numpy array representing observations of population density of the bacterial species.
        s: A numpy array representing observations of substrate concentration.
        temp: A numpy array representing observations of temperature.
        pH: A numpy array representing observations of pH level.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing bacterial growth rate as the result of applying the mathematical function to the inputs.
    """
    """Improved version of `equation_v1`."""
    
    rmax = params[0] * temp**params[1] * pH**params[2]  # maximum growth rate
    K_s = params[3] * temp**params[4] * pH**params[5]   # half-saturation constant for substrate
    rho = params[6]                                     # shape parameter (0 < rho < 1)
    k = params[7]                                       # constant for logistic growth
    μ_max = rmax / (1 + rho)                             # maximum specific growth rate in logistic growth
    μ_0 = params[8]                                      # initial specific growth rate
    
    S_utilization = rmax * s / (K_s + s)  # substrate utilization term
    
    specific_growth_rate = μ_max * S_utilization
    growth_rate = specific_growth_rate * (k * b / (k * b + 1))
    
    return growth_rate

