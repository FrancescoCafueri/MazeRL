
import numpy as np
import random
import pickle
import os


def epsilon_greedy_action(Q, state, epsilon, action_space_size=4):
    if random.uniform(0, 1) < epsilon:
        return np.random.choice(range(action_space_size))
    else:
        agent_pos = tuple(state["agent"])
        # Include key status in state representation
        key_status = tuple(state["keys"]) if "keys" in state else (0, 0)
        state_key = agent_pos + key_status
        return np.argmax(Q[state_key])
    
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
    #Q = np.zeros((env.n_rows, env.n_columns, 4))  # Initialize Q-table
    Q_shape = (env.n_rows, env.n_columns, 2, 2, 4)  # Initialize Q-table with small random values
    Q = np.random.uniform(low=-0.01, high=0.01, size=Q_shape)


    for episode in range(num_episodes):
        state, _ = env.reset()
        action = epsilon_greedy_action(Q, state, epsilon)
        done = False
        truncated = False
        while not done and not truncated:
            next_state, reward, done, truncated, _ = env.step(action)
            next_action = epsilon_greedy_action(Q, next_state, epsilon)
            
            # Create state keys with key status
            current_keys = tuple(state["keys"]) if "keys" in state else (0, 0)
            next_keys = tuple(next_state["keys"]) if "keys" in next_state else (0, 0)
            
            current_state_key = tuple(state["agent"]) + current_keys
            next_state_key = tuple(next_state["agent"]) + next_keys
            
            # Clip and update
            clipped_reward = np.clip(reward, -10, 10)
            td_target = clipped_reward + gamma * Q[next_state_key][next_action]
            td_error = td_target - Q[current_state_key][action]
            Q[current_state_key][action] += alpha * td_error


            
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
    
    from ostacoli_v2 import OstacoliV2

    env = OstacoliV2()

    num_episodes = 20000
    alpha = 0.01  # Learning rate
    gamma = 0.99  # Discount factor
    epsilon_start = 0.5  # Exploration rate
    epsilon_decay = 0.995  # Decay factor for epsilon


    Q = None
    for episode in range(num_episodes):
        epsilon = max(0.01, epsilon_start * (epsilon_decay ** episode))
        if Q is None:
            Q = sarsa(env, 1, alpha, gamma, epsilon)
        else:
            Q = sarsa(env, 1, alpha, gamma, epsilon, initial_Q=Q)

    print("Learned Q-values:")
    print("\nQ-table stats:")
    print(f"Min: {np.nanmin(Q):.2f}, Max: {np.nanmax(Q):.2f}")
    print(f"NaN count: {np.sum(np.isnan(Q))}, Inf count: {np.sum(np.isinf(Q))}")
    print(Q)


