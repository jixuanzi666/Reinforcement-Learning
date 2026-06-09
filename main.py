import numpy as np
from state import MDP


if __name__ == "__main__":
    mdp = MDP(13, 3)
    V_pi = mdp.V.copy()
    print(V_pi)
    mdp.apply_V_optimized_backup_to_converged("从V^pi开始value-iteration")
    V_star = mdp.V.copy()
    print(V_star)
    print(np.max(np.abs(np.asarray(V_pi) - np.asarray(V_star))))
    print(mdp.get_greedy_policy())
