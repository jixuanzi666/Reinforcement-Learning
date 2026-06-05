import random
import numpy as np
import matplotlib.pyplot as plt
from policies import initial_policy
from policies import greedy_policy
from evaluate import policy_evaluation
from evaluate import compute_V_infinity_norm
from evaluate import apply_bellman_backup
from evaluate import V_to_Q


if __name__ == "__main__":
    gamma = 0.9

    print("\n当前策略policy1:\n", initial_policy())
    print("\n接下来评估当前策略的V1(s)")
    V_grid, is_converged = policy_evaluation(initial_policy(), gamma, 100)
    print("当前gamma的迭代轮次是否让V1(s)收敛：", is_converged)
    print("\n初始V1(s):\n", V_grid)

    for iteration in range(100):
        V_grid_new = apply_bellman_backup(V_grid, gamma)
        diff = compute_V_infinity_norm(V_grid, V_grid_new)
        V_grid = V_grid_new
        print("\niteration =", iteration)
        print(V_grid)
        if diff < 0.01:
            print("V(s) 收敛！")
            break

    policy2 = greedy_policy(V_grid, gamma)
    print("\n最终策略:")
    print(policy2) 
