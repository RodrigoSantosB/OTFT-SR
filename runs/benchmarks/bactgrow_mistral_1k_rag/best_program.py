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
    """ Improved version of equation_v1 with additional logarithmic terms for increased accuracy """
    
    growth_rate = np.empty_like(b)
    params_length = len(params)
    
    # Calculate logarithmic terms
    s_log = np.log(s + 1e-5)  # Add a small value to prevent logarithm of zero
    temp_log = np.log(temp + 1e-3)  # Add a small value to prevent logarithm of zero
    pH_log = np.log(np.abs(pH - 7))  # Calculate logarithm of absolute pH deviation from neutrality
    
    for i in range(len(b)):
        growth_rate[i] = (params[0] * (1 - np.exp(-params[params_length - 1] * b[i]))) * (params[1] * (1 - np.exp(-params[params_length - 2] * s_log[i])))\
                        * params[2] * np.exp(params[3] * temp_log[i]) * params[params_length - 4] * np.exp(params[params_length - 3] * pH_log[i])
    
    return growth_rate

