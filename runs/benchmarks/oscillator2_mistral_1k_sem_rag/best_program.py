def equation(t: np.ndarray, x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for acceleration in a damped nonlinear oscillator

    Args:
        t: A numpy array representing time.
        x: A numpy array representing observations of current position.
        v: A numpy array representing observations of velocity.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing acceleration as the result of applying the mathematical function to the inputs.
    """
    """Improved version of `equation_v1`."""
    
    # Damping term
    damping = params[0] * x
    
    # Linear term (damping coefficient multiplied by position and velocity)
    linear = params[1] * (params[2] * x + v)
    
    # Nonlinear term (quadratic in position and velocity)
    nonlinear = params[3] * x**2 + params[4] * x * v + params[5] * v**2
    
    # Driving force
    driving_force = params[6] * np.sin(t)
    
    # Damping force (exponential decay)
    gamma = params[7]
    damping_force = -gamma * x
    
    # Speed of response
    speed = params[8]
    kappa = params[9]
    
    # Total acceleration, incorporating damping, linear term, nonlinear term, driving force, damping force, speed of response, and frequency modifier (kappa)
    dv = (linear + nonlinear + damping_force + driving_force) / (1 + speed * (x**2 + v**2)) - kappa * (speed - 1) * x * v
    return dv

