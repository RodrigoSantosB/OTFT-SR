def equation(x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for acceleration in a damped nonlinear oscillator

    Args:
        x: A numpy array representing observations of current position.
        v: A numpy array representing observations of velocity.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing acceleration as the result of applying the mathematical function to the inputs.
    """
    """ Mathematical function for acceleration in a damped nonlinear oscillator
    
    Args:
        x: A numpy array representing observations of current position.
        v: A numpy array representing observations of velocity.
        params: Array of numeric constants or parameters to be optimized
    
    Return:
        A numpy array representing acceleration as the result of applying the mathematical function to the inputs.
    """
    
    # Linear position term from Ref [R1], [R2], and [R4]
    a_linear = params[0] * x + params[1]
    
    # Nonlinear position term from Ref [R1]
    a_nonlinear = params[2] * x ** 3
    
    # Damping term including fractional term from Ref [R1] and nonlinear damping term from Ref [R3]
    a_damping = params[3] * (params[4] * (np.abs(v) ** (2 * params[4]))) if params[4] != 0.0 else 0.0
    a_damping_nl = params[5] * np.sign(v) * np.abs(v) ** (2 * params[5])
    
    # Driving force term from Ref [R3]
    a_driving = params[6] * x * v
    
    return a_linear + a_nonlinear + a_damping + a_driving - a_damping_nl

