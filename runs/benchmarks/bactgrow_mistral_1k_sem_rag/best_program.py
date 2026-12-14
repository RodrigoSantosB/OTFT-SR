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
    
    v_max = params[0]  # maximum growth rate proportional to the growth for ideal substrate concentration, temperature, and pH
    Ks = params[1]  # substrate half-saturation constant
    Kt = params[2]  # temperature half-saturation constant
    Kh = params[3]  # pH half-saturation constant
    r = params[4]  # found by observing the slope of growth rate vs density at low density
    M = params[5]  # maximum population density limit (the asymptotic value)
    hs_factor = params[6]  # exponential factor controlling the width of substrate, temperature, and pH half-saturation curves
    
    sigmoid = lambda x: 1 / (1 + np.exp(-x))
    
    growth_rate = v_max * hs_factor * sigmoid((s - Ks) / hs_factor) * sigmoid((temp - Kt) / hs_factor) * sigmoid((pH - Kh) / hs_factor) * (r * sigmoid(1.3 * (M - b)) + 1.)
    
    return np.array([growth_rate])

