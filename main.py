import random
import numpy as np
import matplotlib.pyplot as plt
from policies import initial_policy
from evaluate import policy_evaluation


if __name__ == "__main__":
    V_grid, is_converged = policy_evaluation(initial_policy(), 0.9, 100)
    print("当前gamma的迭代轮次是否让V(s)收敛：", is_converged)

    print(V_grid)
    
