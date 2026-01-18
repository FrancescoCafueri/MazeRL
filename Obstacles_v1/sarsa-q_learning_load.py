from sarsaTrain import GoalFixedEnv
from Ostacoli_v1 import Ostacoli_v1
import numpy as np

loaded_Q = load_q_table()
env = Ostacoli_v1()
state, _ = env.reset()

done = False

episode = 100

for episode in range(episode):
    state, _ = env.reset()
    total_reward = 0
    done = False
    step_count = 0

    while not done:
        action = np.argmax(loaded_Q[tuple(state["agent"])])
        state, reward, done, truncated,_ = env.step(action)
            
            
        print(f"Action: {action}, Done: {done}")