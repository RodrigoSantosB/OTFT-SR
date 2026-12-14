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
    m, c, k_nl, f, eq_pos, a = params[0], params[1], params[2], params[3], params[4], params[5]
    k_1 = k_nl
    k_2 = params[6] * np.power(x - eq_pos, 6)
    k_3 = params[7] * np.power(x - eq_pos, 4)
    k_4 = params[8] * np.power(x - eq_pos, 2)
    
    x_diff = x - eq_pos
    x = (k_1 + k_2 + k_3 + k_4) / ((4 * np.pi * np.pi * m) * (2*np.pi**2)) - c * v + f / m
    return np.gradient(x)

