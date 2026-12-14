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
    
    # Linear damping term
    linear_damping = -params[0] * v  # damping coefficient
    
    # Nonlinear damping terms, in possible combinations (cubic, quartic)
    nonlinear_damping_a = params[1] * (x**3 if params[8] == 0 else v**3)   # nonlinear damping for unpure quadratic nonlinear damping (if equal to 0, use v**3)
    
    # Restoring force terms, in possible combinations (linear, quadratic, cubic)
    restoring_a = params[2] * x              # pure restoring force
    restoring_b = params[3] * np.abs(x)**2    # unpure restoring force (quadratic)
    restoring_c = params[4] * x**3           # unpure restoring force (cubic)
    
    # Driving force term
    driving_force = params[5] * np.cos(params[6] * t + params[7])
    
    acceleration = (linear_damping + nonlinear_damping_a + restoring_a + restoring_b + restoring_c) + driving_force
    
    return acceleration

