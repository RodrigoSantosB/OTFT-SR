def equation(strain: np.ndarray, temp: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for stress in Aluminium rod

    Args:
        strain: A numpy array representing observations of strain.
        temp: A numpy array representing observations of temperature.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing stress as the result of applying the mathematical function to the inputs.
    """
    """Improved version of `equation_v1`."""
    """ Mathematical function for stress in Aluminium rod
    
    Args:
        strain: A numpy array representing observations of strain.
        temp: A numpy array representing observations of temperature.
        params: Array of numeric constants or parameters to be optimized
    
    Return:
        A numpy array representing stress as the result of applying the mathematical function to the inputs.
    """
    
    E = params[0]    # Young's modulus
    γ = params[1]    # Poisson's ratio
    σ_Y = params[2]  # Yield stress
    n = params[3]    # Strain hardening exponent
    K = params[4]    # Hardening constant
    
    stress = np.zeros(strain.shape)
    
    for i in range(len(strain)):
        if strain[i] < σ_Y / E:
            stress[i] = E * strain[i]
        else:
            stress[i] = σ_Y + K * (strain[i] - σ_Y/E)**(1+n)  # using the Bauschinger equation for the strain hardening effect
    
    stress *= params[5] * (1 + params[6]*temp + params[7]*temp**2 + params[8]*temp**3)  # temperature dependence
    
    return stress

