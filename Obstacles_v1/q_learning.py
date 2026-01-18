import numpy as np
import random
import pickle
import os
from warnings import warn

def epsilon_greedy_action(Q, state, epsilon, action_space_size=4):
    """Choose action using ε-greedy policy"""
    if random.uniform(0, 1) < epsilon:
        return np.random.choice(range(action_space_size))
    else:
        agent_pos = tuple(state["agent"])
        return np.argmax(Q[agent_pos[0], agent_pos[1]])

def save_q_table(Q, filename='q_table.pkl'):
    """Save Q-table to file"""
    if np.any(np.isnan(Q)) or np.any(np.isinf(Q)):
        warn("Q-table contains NaN/inf values when saving!")
    with open(filename, 'wb') as f:
        pickle.dump(Q, f)
    print(f"Q-table saved to {filename}")

def load_q_table(filename='q_table.pkl'):
    """Load Q-table from file"""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"No saved Q-table found at {filename}")
    with open(filename, 'rb') as f:
        Q = pickle.load(f)
    if np.any(np.isnan(Q)) or np.any(np.isinf(Q)):
        warn("Loaded Q-table contains NaN/inf values!")
    print(f"Q-table loaded from {filename}")
    return Q

def q_learning(env, num_episodes, alpha, gamma, epsilon, save_model=True):
    # Initialize Q-table with small random values
    Q = np.random.uniform(low=-0.01, high=0.01, 
                         size=(env.n_rows, env.n_columns, 4))
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        truncated = False
        
        while not done and not truncated:
            # Choose action using ε-greedy
            action = epsilon_greedy_action(Q, state, epsilon)
            
            # Take action
            next_state, reward, done, truncated, _ = env.step(action)

            current_pos = tuple(state["agent"])
            next_pos = tuple(next_state["agent"])
            
            # Q-learning update (key difference from SARSA)
            best_next_action = np.argmax(Q[next_pos[0], next_pos[1]])
            td_target = reward + gamma * Q[next_pos[0], next_pos[1], best_next_action]
            td_error = td_target - Q[current_pos[0], current_pos[1], action]
            Q[current_pos[0], current_pos[1], action] += alpha * td_error

            # Periodic checks for numerical stability
            if episode % 100 == 0:
                Q = np.clip(Q, -100, 100)
                Q[np.isnan(Q)] = 0.0
                Q[np.isinf(Q)] = 0.0

            state = next_state
            print(f"Episode {episode}, Reward: {reward:.2f}", end='\r')

        # Decay epsilon
        epsilon = max(0.01, epsilon * 0.995)

    if save_model:
        save_q_table(Q)
    return Q

if __name__ == "__main__":
    from GoalFixed import GoalFixedEnv
    from Ostacoli_v1 import Ostacoli_v1
    env = Ostacoli_v1()

    # Hyperparameters
    num_episodes = 5000
    alpha = 0.05    # Learning rate
    gamma = 0.9    # Discount factor
    epsilon = 0.2  # Exploration rate

    # Train with Q-learning
    Q = q_learning(env, num_episodes, alpha, gamma, epsilon)

    # Print Q-table stats
    print("\nTraining completed!")
    print(f"Min Q-value: {np.nanmin(Q):.2f}")
    print(f"Max Q-value: {np.nanmax(Q):.2f}")
    print(f"NaN count: {np.sum(np.isnan(Q))}")

    # To test the learned policy:
    # state, _ = env.reset()
    # done = False
    # while not done:
    #     action = np.argmax(Q[tuple(state["agent"])])
    #     state, _, done, _, _ = env.step(action)
    #     env.render()