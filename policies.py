import numpy as np

def initial_policy():
    policy_grid = np.full((4, 4, 4), 0.25)
    return policy_grid