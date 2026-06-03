import random
import numpy as np
import matplotlib.pyplot as plt

def reward_at_pos(row, col):
    if row == 3 and col == 3:
        return 0
    else:
        return -1
    
def get_delta(grid_old, grid_new):
    max_delta = 0
    for row in range(4):
        for col in range(4):
            max_delta = max(max_delta, abs(grid_old[row][col] - grid_new[row][col]))
    return max_delta


if __name__ == "__main__":
    grid = np.zeros((4, 4))
    grid_buffer = np.zeros((4, 4))
    gamma = 0.9
    epoch = 100

    # 我思考了：如果用 4 * 4 的表格表示 V，那 V 等效于 16 个独立的函数，
    # 每次更新只影响其中一个函数，
    # 好像也没有什么无偏不无偏的顾忌了，整个环境我都清楚。
    # 额不对，迭代过程会用到周围的 V 的值，所以不是独立的 16 个函数。
    # 一次性直接先把其中一个函数迭代多次肯定不行，周边的函数一更新，原来的收敛结果就会被打破。
    # 我要同步更新所有函数，等所有函数都更新完了才算迭代了一轮。

    # 方案1
    delta_list1 = []
    for i in range(epoch):
        for row in range(4):
            for col in range(4):
                if row == 3 and col == 3:
                    break
                up = max(row - 1, 0)
                down = min(row + 1, 3)
                left = max(col - 1, 0)
                right = min(col + 1, 3)
                grid_buffer[row][col] = 0.25 * (reward_at_pos(up, col) + gamma * grid[up][col]) + 0.25 * (reward_at_pos(down, col) + gamma * grid[down][col]) + 0.25 * (reward_at_pos(row, left) + gamma * grid[row][left]) + 0.25 * (reward_at_pos(row, right) + gamma * grid[row][right])
        
        # 计算delta
        delta_list1.append(get_delta(grid, grid_buffer))
        grid = grid_buffer.copy()
    print("measure 1:")
    print(grid)
    
    grid = np.zeros((4, 4))
    grid_buffer = np.zeros((4, 4))

    # 方案2
    delta_list2 = []
    for i in range(epoch):
        for j in range(16):
            row = random.randint(0, 3)
            col = random.randint(0, 3)
            if row == 3 and col == 3:
                continue
            up = max(row - 1, 0)
            down = min(row + 1, 3)
            left = max(col - 1, 0)
            right = min(col + 1, 3)
            grid_buffer[row][col] = 0.25 * (reward_at_pos(up, col) + gamma * grid[up][col]) + 0.25 * (reward_at_pos(down, col) + gamma * grid[down][col]) + 0.25 * (reward_at_pos(row, left) + gamma * grid[row][left]) + 0.25 * (reward_at_pos(row, right) + gamma * grid[row][right])
        
        # 计算delta
        delta_list2.append(get_delta(grid, grid_buffer))
        grid = grid_buffer.copy()
    print("measure 2:")
    print(grid)

    grid = np.zeros((4, 4))

    # 方案3
    delta_list3 = []
    for i in range(epoch):
        max_delta = 0
        for row in range(4):
            for col in range(4):
                if row == 3 and col == 3:
                    break
                up = max(row - 1, 0)
                down = min(row + 1, 3)
                left = max(col - 1, 0)
                right = min(col + 1, 3)
                new = 0.25 * (reward_at_pos(up, col) + gamma * grid[up][col]) + 0.25 * (reward_at_pos(down, col) + gamma * grid[down][col]) + 0.25 * (reward_at_pos(row, left) + gamma * grid[row][left]) + 0.25 * (reward_at_pos(row, right) + gamma * grid[row][right])
                max_delta = max(max_delta, abs(new - grid[row][col]))
                grid[row][col] = new
        delta_list3.append(max_delta)

    print("measure 3:")
    print(grid)
    
    grid = np.zeros((4, 4))
    grid_buffer = np.zeros((4, 4))

    grid = np.zeros((4, 4))

    # 方案4
    delta_list4 = []
    for i in range(epoch):
        max_delta = 0
        for j in range(16):
            row = random.randint(0, 3)
            col = random.randint(0, 3)
            if row == 3 and col == 3:
                continue
            up = max(row - 1, 0)
            down = min(row + 1, 3)
            left = max(col - 1, 0)
            right = min(col + 1, 3)
            new = 0.25 * (reward_at_pos(up, col) + gamma * grid[up][col]) + 0.25 * (reward_at_pos(down, col) + gamma * grid[down][col]) + 0.25 * (reward_at_pos(row, left) + gamma * grid[row][left]) + 0.25 * (reward_at_pos(row, right) + gamma * grid[row][right])
            max_delta = max(max_delta, abs(new - grid[row][col]))
            grid[row][col] = new
        
        delta_list4.append(max_delta)
    print("measure 4:")
    print(grid)

    # 找到首次小于0.05的索引
    def find_convergence_epoch(delta_list, threshold=0.05):
        for i, delta in enumerate(delta_list):
            if delta < threshold:
                return i
        return None

    # 获取收敛点
    epoch1 = find_convergence_epoch(delta_list1)
    epoch2 = find_convergence_epoch(delta_list2)
    epoch3 = find_convergence_epoch(delta_list3)
    epoch4 = find_convergence_epoch(delta_list4)

    # 绘图
    fig, ax = plt.subplots(2, 2)
    ax[0][0].plot(range(epoch), delta_list1)
    ax[0][0].set_title('measure 1')
    if epoch1 is not None:
        ax[0][0].axvline(x=epoch1, color='red', linestyle='--', linewidth=2)
        print("epoch1:",epoch1)

    ax[0][1].plot(range(epoch), delta_list2)
    ax[0][1].set_title('measure 2')
    if epoch2 is not None:
        ax[0][1].axvline(x=epoch2, color='red', linestyle='--', linewidth=2)

    ax[1][0].plot(range(epoch), delta_list3)
    ax[1][0].set_title('measure 3')
    if epoch3 is not None:
        ax[1][0].axvline(x=epoch3, color='red', linestyle='--', linewidth=2)

    ax[1][1].plot(range(epoch), delta_list4)
    ax[1][1].set_title('measure 4')
    if epoch4 is not None:
        ax[1][1].axvline(x=epoch4, color='red', linestyle='--', linewidth=2)

    plt.savefig('output1.png')
    plt.show()
    
