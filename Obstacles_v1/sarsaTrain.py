
import numpy as np
import random
import pickle
import os


def epsilon_greedy_action(Q, state, epsilon, action_space_size=4):
    if random.uniform(0, 1) < epsilon:
        return np.random.choice(range(action_space_size))
    else:
        agent_pos = tuple(state["agent"])
        return np.argmax(Q[agent_pos[0], agent_pos[1]])
    
def save_q_table(Q, filename="q_table.pkl"):
    with open(filename, 'wb') as f:
        pickle.dump(Q, f)
    print(f"Q-table saved to {filename}")

def load_q_table(filename="q_table.pkl"):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"No saved Q-table found at {filename}")
    with open(filename, 'rb') as f:
        Q = pickle.load(f)
    print(f"Q-table loaded from {filename}")
    return Q

    
def sarsa(env, num_episodes, alpha, gamma, epsilon, save_model=True):
    
    Q = np.random.uniform(low = -0.01, high=  0.01, size =(env.n_rows, env.n_columns, 4))  # Initialize Q-table with small random values

    for episode in range(num_episodes):
        state, _ = env.reset()
        action = epsilon_greedy_action(Q, state, epsilon)
        done = False
        truncated = False
        while not done and not truncated:
            next_state, reward, done, truncated, _ = env.step(action)
            next_action = epsilon_greedy_action(Q, next_state, epsilon)

            current_pos = tuple(state["agent"])
            next_pos = tuple(next_state["agent"])

            clipped_reward = np.clip(reward, -10, 10) #----------
            td_target = clipped_reward + gamma * Q[next_pos[0], next_pos[1], next_action] #--------
            if np.isinf(td_target) or np.isnan(td_target):
                print(f"Warning: TD target is {td_target} for state {current_pos} and action {action}. Clipping reward to 0.")
                td_target = 0 #------------
            
            td_error = td_target - Q[current_pos[0], current_pos[1], action] #---------
            update = alpha * td_error #------------
            Q[current_pos[0], current_pos[1], action] += update #------------


            
            if episode %100 ==0:
                Q = np.clip(Q, -100, 100)
                Q[np.isnan(Q)] = 0.0       # Replace NaN with 0
                Q[np.isinf(Q)] = 0.0

            state = next_state
            action = next_action
            print(f"Reward.{reward}")
        
        

    if save_model:
        save_q_table(Q)
    return Q


    
if __name__ == "__main__":
    from GoalFixed import GoalFixedEnv
    from Ostacoli_v1 import Ostacoli_v1
    
    env = Ostacoli_v1()

    num_episodes = 5000
    alpha = 0.05  # Learning rate
    gamma = 0.99  # Discount factor
    epsilon = 0.3  # Exploration rate

    Q = sarsa(env, num_episodes, alpha, gamma, epsilon)

    print("Learned Q-values:")
    print("\nQ-table stats:")
    print(f"Min: {np.nanmin(Q):.2f}, Max: {np.nanmax(Q):.2f}")
    print(f"NaN count: {np.sum(np.isnan(Q))}, Inf count: {np.sum(np.isinf(Q))}")
    print(Q)


