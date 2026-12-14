def equation(x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for acceleration in a damped nonlinear oscillator

    Args:
        x: A numpy array representing observations of current position.
        v: A numpy array representing observations of velocity.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing acceleration as the result of applying the mathematical function to the inputs.
    """
    """Mathematics equation for acceleration in a damped nonlinear oscillator
    
    Note: This function is an improved version of `equation_v1`.
    
    Args:
        x: A numpy array representing observations of current position.
        v: A numpy array representing observations of velocity.
        params: Array of numeric constants or parameters to be optimized
    
    Return:
        A numpy array representing acceleration as the result of applying the mathematical function to the inputs.
    """
    
    # Define damping coefficient
    b = params[0]
    
    # Compute natural frequency and angular frequency
    w_0 = params[1]
    omega_0 = 2 * np.pi * w_0
    
    # Compute driving force
    A = params[2]
    F_ext = A * np.sin(omega_0 * x)
    
    # Compute nonlinear term (cubic damping)
    nonlinear_term = params[3] * (np.abs(v))**3
    
    # Compute acceleration
    a = (b*v + F_ext - params[4] * x * v - params[5] * x**3 - params[6] * v**3) / params[7]
    
    return a

