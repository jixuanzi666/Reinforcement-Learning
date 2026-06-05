import numpy as np

def reward_at_pos(row, col):
    if row == 3 and col == 3:
        return 0
    else:
        return -1
    
def V_to_Q(V_grid, gamma):
    Q_grid = np.zeros((4, 4, 4))
    V_grid[3][3] = 0
    for row in range(4):
        for col in range(4):
            if row == 3 and col == 3:
                break
            up = max(row - 1, 0)
            down = min(row + 1, 3)
            left = max(col - 1, 0)
            right = min(col + 1, 3)
            Q_grid[row][col][0] = reward_at_pos(up, col) + gamma * V_grid[up][col]
            Q_grid[row][col][1] = reward_at_pos(down, col) + gamma * V_grid[down][col]
            Q_grid[row][col][2] = reward_at_pos(row, left) + gamma * V_grid[row][left]
            Q_grid[row][col][3] = reward_at_pos(row, right) + gamma * V_grid[row][right]
    return Q_grid
    
    
def get_delta(grid_old, grid_new):
    max_delta = 0
    for row in range(4):
        for col in range(4):
            max_delta = max(max_delta, abs(grid_old[row][col] - grid_new[row][col]))
    return max_delta

def policy_evaluation(policy, gamma, iterations):
    # 输入：策略 + γ + 迭代次数
    # 输出：V(s)
    # 内部逻辑：根据policy[row][col]选择动作，更新V
    grid = np.zeros((4, 4))
    grid_buffer = np.zeros((4, 4))
    delta_list = []
    for i in range(iterations):
        for row in range(4):
            for col in range(4):
                if row == 3 and col == 3:
                    break
                up = max(row - 1, 0)
                down = min(row + 1, 3)
                left = max(col - 1, 0)
                right = min(col + 1, 3)
                action_probability = policy[row][col]
                grid_buffer[row][col] = action_probability[0] * (reward_at_pos(up, col) + gamma * grid[up][col]) + action_probability[1] * (reward_at_pos(down, col) + gamma * grid[down][col]) + action_probability[2] * (reward_at_pos(row, left) + gamma * grid[row][left]) + action_probability[3] * (reward_at_pos(row, right) + gamma * grid[row][right])
        
        # 计算delta
        delta_list.append(get_delta(grid, grid_buffer))
        grid = grid_buffer.copy()
    return grid, delta_list[-1] < 0.05