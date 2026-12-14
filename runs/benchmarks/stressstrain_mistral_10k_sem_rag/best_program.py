def equation(strain: np.ndarray, temp: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for stress in Aluminium rod

    Args:
        strain: A numpy array representing observations of strain.
        temp: A numpy array representing observations of temperature.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing stress as the result of applying the mathematical function to the inputs.
    """
    """ Mathematically model the stress in an aluminum rod considering strain-hardening and strain-softening effects.
    
    Args:
        strain: A numpy array representing observations of strain.
        temp: A numpy array representing observations of temperature.
        params: Array of numeric constants or parameters to be optimized
    
    Return:
        A numpy array representing stress as the result of applying the mathematical function to the inputs.
    """
    
    # Yield Strength, Sy
    a = params[0]  # Y-intercept
    c = params[1]  # Slope for the power-law term
    d = params[2]  # Power-law exponent
    Sy = a + c * temp**d
    
    # Exponential factor coefficient
    D = params[3]
    e = params[4] * np.exp(D * temp)
    
    # Plastic Strain offset
    epsilon_p = params[5]
    
    # Hardening coefficient
    H = params[6]
    n = params[7]  # hardening exponent
    
    # Stress
    Strain_norm = np.abs(strain - epsilon_p)
    stress = Sy * (1 + H * np.power(Strain_norm, n)) * np.exp((Strain_norm - epsilon_p) / e)
    
    return stress

