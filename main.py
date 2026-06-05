import random
import numpy as np
import matplotlib.pyplot as plt
from policies import initial_policy
from evaluate import policy_evaluation
from policies import greedy_policy


if __name__ == "__main__":
    gamma = 0.9

    print("\n当前策略policy1:\n", initial_policy())
    print("\n接下来评估当前策略的V1(s)")
    V_grid, is_converged = policy_evaluation(initial_policy(), gamma, 100)
    print("当前gamma的迭代轮次是否让V1(s)收敛：", is_converged)
    print("\n初始V1(s):\n", V_grid)

    policy2 = greedy_policy(V_grid, gamma)
    print("\n当前策略policy2:\n", policy2)

    print("\n接下来评估当前策略的V2(s)")
    V_grid2, is_converged2 = policy_evaluation(policy2, gamma, 100)
    print("当前gamma的迭代轮次是否让新的V2(s)收敛：", is_converged2)
    print("\n新的V2(s):\n", V_grid2)

    policy3 = greedy_policy(V_grid2, gamma)
    print("\n当前策略policy3:\n", policy3)

    print("\n接下来评估当前策略的V3(s)")
    V_grid3, is_converged3 = policy_evaluation(policy3, gamma, 100)
    print("当前gamma的迭代轮次是否让新的V3(s)收敛：", is_converged3)
    print("\n新的V3(s):\n", V_grid3)


    
