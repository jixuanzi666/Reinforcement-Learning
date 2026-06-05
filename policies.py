import numpy as np
from evaluate import V_to_Q
def initial_policy():
    policy_grid = np.full((4, 4, 4), 0.25)
    return policy_grid

def greedy_policy(V_grid, gamma):
    Q_grid = V_to_Q(V_grid, gamma)
    output_policy = np.zeros((4, 4, 4))
    for row in range(4):
        for col in range(4):

            if row == 3 and col == 3:
                break

            counter = -999999999
            pos = -1
            for i in range(4):
                if Q_grid[row][col][i] > counter:
                    counter = Q_grid[row][col][i]
                    pos = i

            for i in range(4):
                if i == pos:
                    output_policy[row][col][i] = 1
                else:
                    output_policy[row][col][i] = 0
    return output_policy
    
