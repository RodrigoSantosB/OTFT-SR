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
    
    Youngs_modulus = params[0]
    shear_modulus = params[1] * (1 + params[2] * (temp - 25))
    
    # Plastic response:
    strain_limit = params[3] - params[4] * temp
    stress = shear_modulus * np.minimum(strain, strain_limit)
    # Elastic response:
    stress += Youngs_modulus * np.maximum(strain - strain_limit, 0)
    # Strain-temperature coupling:
    strain_correction = params[5] * strain * (params[6] * temp - 1)
    stress += strain_correction
    
    hardening = params[7] * strain**2
    stress += hardening
    
    return stress

