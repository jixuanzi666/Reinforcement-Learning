import math
import numpy as np

class MDP:
    def __init__(self, s1=10, s2=10, gamma=0.9):
        if not self.check_if_state_valid(s1) or not self.check_if_state_valid(s2):
            raise ValueError(f"State values must be between 0 and 20. Got s1={s1}, s2={s2}")
        self.state = (s1, s2)
        self.policy = np.zeros((21, 21), dtype=int)
        self.gamma = gamma
        self.V = np.zeros((21, 21))
        self.evaluate_policy("评估全0策略的价值V")


    def get_state(self):
        return self.state
    
    @staticmethod
    def check_if_state_valid(s):
        return s >= 0 and s <= 20
    

    def set_state(self, s1_new, s2_new):
        if not self.check_if_state_valid(s1_new) or not self.check_if_state_valid(s2_new):
            raise ValueError(f"State values must be between 0 and 20. Got s1={s1_new}, s2={s2_new}")
        self.state = (s1_new, s2_new)

    
    def get_valid_actions(self):
        valid_actions = []
        for action in range(-5, 5 +1):
            if self.check_if_state_valid(self.state[0] - action) and self.check_if_state_valid(self.state[1] + action):
                valid_actions.append(action)
        return valid_actions
    

    def get_valid_actions_at_state(self, state):
        state_old = self.state
        self.set_state(state[0], state[1])
        valid_actions = []
        for action in range(-5, 5 +1):
            if self.check_if_state_valid(self.state[0] - action) and self.check_if_state_valid(self.state[1] + action):
                valid_actions.append(action)
        
        self.state = state_old
        return valid_actions
    
    
    def get_reward_and_state_prob_for_action(self, state, action):
        state_old = self.state
        self.set_state(state[0], state[1])

        valid_actions = self.get_valid_actions()
        if not action in valid_actions:
            raise ValueError(f"Chose action {action} while current state is {self.state}. \n\t{valid_actions} is valid.")

        self.set_state(self.state[0] - action, self.state[1] + action)
        reward = -2 * abs(action)
        
        s1_prob = {}
        for s1d1 in range(0, self.state[0]):
            s1_prob[self.state[0] - s1d1] = (3 ** s1d1 * math.exp(-3)) / math.factorial(s1d1)
        s1_prob[0] = 1 - sum(s1_prob[key] for key in s1_prob.keys())
        
        s2_prob = {}
        for s2d1 in range(0, self.state[1]):
            s2_prob[self.state[1] - s2d1] = (4 ** s2d1 * math.exp(-4)) / math.factorial(s2d1)
        s2_prob[0] = 1 - sum(s2_prob[key] for key in s2_prob.keys())

        reward += sum(prob * 10 * (self.state[0]-s1_new) for s1_new, prob in s1_prob.items()) + sum(prob * 10 * (self.state[1]-s2_new) for s2_new, prob in s2_prob.items())
        
        s1_prob_addition = {}
        for s1 in s1_prob.keys():
            accumulated_prob = 0
            for s1d2 in range(1, 20 - s1):
                p = s1_prob[s1] * (3 ** s1d2 * math.exp(-3)) / math.factorial(s1d2)
                s1_prob_addition[s1 + s1d2] = s1_prob_addition.get(s1 + s1d2, 0) + p
                accumulated_prob += p
            s1_prob_addition[20] = s1_prob_addition.get(20, 0) + s1_prob[s1] * (1 - math.exp(-3)) - accumulated_prob
        for s1 in range(0, 20 + 1):
            s1_prob[s1] = s1_prob.get(s1, 0) * math.exp(-3) + s1_prob_addition.get(s1, 0)
        
        s2_prob_addition = {}
        for s2 in s2_prob.keys():
            accumulated_prob = 0
            for s2d2 in range(1, 20 - s2):
                p = s2_prob[s2] * (2 ** s2d2 * math.exp(-2)) / math.factorial(s2d2)
                s2_prob_addition[s2 + s2d2] = s2_prob_addition.get(s2 + s2d2, 0) + p
                accumulated_prob += p
            s2_prob_addition[20] = s2_prob_addition.get(20, 0) + s2_prob[s2] * (1 - math.exp(-2)) - accumulated_prob
        for s2 in range(0, 20 + 1):
            s2_prob[s2] = s2_prob.get(s2, 0) * math.exp(-2) + s2_prob_addition.get(s2, 0)

        prob = {}
        for s1 in range(0, 20 + 1):
            for s2 in range(0, 20 + 1):
                prob[(s1, s2)] = s1_prob[s1] * s2_prob[s2]

        self.state = state_old
        return reward, prob
    
    @staticmethod
    def compute_V_infinity_norm(V_0, V_1):
        return np.max(np.abs(np.asarray(V_0) - np.asarray(V_1)))

    def evaluate_policy(self, info):
        for iteration in range(100):
            V_new = np.zeros((21, 21))
            for s1 in range(21):
                for s2 in range(21):
                    expeceted_reward, new_state_prob = self.get_reward_and_state_prob_for_action((s1, s2), self.policy[s1, s2])
                    V_new[s1][s2] = expeceted_reward + self.gamma * sum(prob * self.V[s_new[0]][s_new[1]] for s_new, prob in new_state_prob.items())
            V_infinity_norm = self.compute_V_infinity_norm(self.V, V_new)
            self.V = V_new.copy()
            # print(f"iteration {iteration} diff: {V_infinity_norm}")
            if V_infinity_norm < 0.01:
                print(f"{info}: 收敛！")
                break
    

    def apply_V_optimized_backup_to_converged(self, info):
        for iteration in range(100):
            V_new = np.zeros((21, 21))
            for s1 in range(21):
                 for s2 in range(21):
                    V_max = -999999999
                    for policy in self.get_valid_actions_at_state((s1, s2)):
                        expeceted_reward, new_state_prob = self.get_reward_and_state_prob_for_action((s1, s2), policy)
                        V_max = max(V_max, expeceted_reward + self.gamma * sum(prob * self.V[s_new[0]][s_new[1]] for s_new, prob in new_state_prob.items()))
                    V_new[s1, s2] = V_max
            V_infinity_norm = self.compute_V_infinity_norm(self.V, V_new)
            self.V = V_new.copy()
            # print(f"iteration {iteration} diff: {V_infinity_norm}")
            if V_infinity_norm < 0.01:
                print(f"{info}: 收敛！")
                break


    def get_greedy_policy(self):
        for s1 in range(21):
            for s2 in range(21):
                V_max = -999999999
                for policy in self.get_valid_actions_at_state((s1, s2)):
                    expeceted_reward, new_state_prob = self.get_reward_and_state_prob_for_action((s1, s2), policy)
                    V = expeceted_reward + self.gamma * sum(prob * self.V[s_new[0]][s_new[1]] for s_new, prob in new_state_prob.items())
                    if V > V_max:
                        self.policy[s1, s2] = policy
                        V_max = V
        return self.policy
    

        

