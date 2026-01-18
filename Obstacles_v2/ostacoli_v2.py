from mazelib import Maze
from mazelib.generate.DungeonRooms import DungeonRooms
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import math
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.colors as mcolors
from collections import deque



class OstacoliV2(gym.Env):
    def __init__(self):
        super().__init__()


        self.maze = self.generate_maze()  

        self.visited = set() 

        self.n_rows, self.n_columns = self.maze.shape

        self.min_goal_dist = 8
        #self.max_goal_dist = 6
        

        self.start_pos = (1, 1)
        self.goal_pos = (8, 14)
        
        self.agent_pos = self.start_pos
        self.obstacle =  list(zip(*np.where(self.maze == 2)))
        
        # Define keys positions (fixed)
        self.key1, self.key2 = (11, 1), (1, 8)

        # Define locked walls positions (fixed)
        self.locked_wall1, self.locked_wall2 = (7, 15), (9, 15)

        # Initialize keys state and counter
        self.found_key_1 = False
        self.found_key_2 = False
        self.key_count = 0

        # Initialize wall unlocking state
        self.unlocked_wall1 = False
        self.unlocked_wall2 = False


        self.render_mode = True 
        if self.render_mode:
            self.fig, self.ax = plt.subplots()

        

        self.observation_space = spaces.Dict({

            "grid":   spaces.Box(low=0, high=1,  shape=(self.n_rows, self.n_columns), dtype=np.int8),
            "agent":  spaces.MultiDiscrete([self.n_rows, self.n_columns]),
            "target": spaces.MultiDiscrete([self.n_rows, self.n_columns]),
        })

        self.max_step = 500
        self.step_count = 0
        
        self.action_space = spaces.Discrete(4)

        self._action_to_direction = {
            0: np.array([-1, 0]), 
            1: np.array([0, 1]),  
            2: np.array([1, 0]),  
            3: np.array([0, -1]), 
        }
            

    def reset(self, seed = None):
        super().reset(seed=seed)
        

        self.visites = set() 
        self.step_count = 0

        self.agent_pos = self.start_pos

        #reset keys state
        self.found_key_1 = False
        self.found_key_2 = False

        #reset key count
        self.key_count = 0

        # Reset walls and keys in the maze
        self.maze[self.locked_wall1] = 4
        self.maze[self.locked_wall2] = 4
        self.maze[self.key1] = 3
        self.maze[self.key2] = 3
        
        # Reset wall unlocking state
        self.unlocked_wall1 = False
        self.unlocked_wall2 = False
        
        # Reset distance tracking variables
        if hasattr(self, 'prev_wall_dist'):
            del self.prev_wall_dist
        if hasattr(self, 'prev_goal_dist'):
            del self.prev_goal_dist
        
        # Restore keys in maze 
        self.maze[self.key1[0]][self.key1[1]] = 3  # Key1
        self.maze[self.key2[0]][self.key2[1]] = 3  # Key2'''
        
        # Reset previous distances
        self.prev_wall_dist = None  
        self.prev_goal_dist = None
        
        
        obs = self._get_obs()

        return obs, {}

    def step(self, action):
        
        self.step_count += 1
    
        # Timeout
        if self.step_count >= self.max_step:
            return self._get_obs(), -0.4, False, True, {}

        direction = self._action_to_direction[action]
        new_pos = (self.agent_pos[0] + direction[0],
                self.agent_pos[1] + direction[1])

        # Penalty for each step
        base_reward = -0.1  
        reward = base_reward
        done = False
        truncated = False
        moved = False

        # Check movement validity
        if (0 <= new_pos[0] < self.n_rows and 0 <= new_pos[1] < self.n_columns):
            cell_value = self.maze[new_pos[0]][new_pos[1]]
            
            #  agent can walk on free cells (0), obstacles (2), keys (3)
            if cell_value in [0, 2, 3]: 
                self.agent_pos = new_pos
                moved = True
                
            # Wall unlocking (requires at least 1 key)
            elif cell_value == 4:
                if new_pos == self.locked_wall1 and self.key_count > 0 and not self.unlocked_wall1:
                    self.maze[new_pos[0]][new_pos[1]] = 0
                    self.unlocked_wall1 = True
                    self.agent_pos = new_pos
                    reward = base_reward + 10.0 
                    moved = True
                elif new_pos == self.locked_wall2 and self.key_count > 1 and not self.unlocked_wall2:
                    self.maze[new_pos[0]][new_pos[1]] = 0
                    self.unlocked_wall2 = True
                    self.agent_pos = new_pos
                    reward = base_reward + 10.0
                    moved = True
                else:
                    # Penalty for trying locked wall without keys
                    reward = base_reward - 2.0  
        else:
            # Penalty for hitting walls or going out of bounds
            reward = base_reward - 1.0  

        # Key collection
        if not self.found_key_1 and tuple(self.agent_pos) == self.key1:
            self.found_key_1 = True
            self.key_count += 1
            reward = base_reward + 5.0 
            # Remove key from maze
            self.maze[self.key1[0]][self.key1[1]] = 0
            
        elif not self.found_key_2 and tuple(self.agent_pos) == self.key2:
            self.found_key_2 = True
            self.key_count += 1
            reward = base_reward + 5.0
            self.maze[self.key2[0]][self.key2[1]] = 0

        # Obstacle penalty
        if tuple(self.agent_pos) in self.obstacle:
            reward = base_reward - 5.0

        # Goal condition - only valuable with keys
        if moved and tuple(self.agent_pos) == tuple(self.goal_pos):
            if self.key_count >0:
                # reward scale with number of keys collected
                reward = base_reward + 100 * (self.key_count/self.key_count)
                done = True
            else:
                # If goal reached without keys, give a negative reward (i used this for debugging)
                reward = base_reward - 10.0  

        if self.key_count > 0:

            ''' Reward shaping. I decided that once the agent has collected a key, a hint given as the distance to the closest locked wall is provided.
                So the agent get a reward based on how close it is to the locked walls,
                Similarly, he get a hint about the goal position only after unlocking both walls.
                '''
    
            if not (self.unlocked_wall1 and self.unlocked_wall2):
                active_walls = []
                if not self.unlocked_wall1:
                    active_walls.append(self.locked_wall1)
                if not self.unlocked_wall2:
                    active_walls.append(self.locked_wall2)
                closest_wall = min(active_walls, key=lambda w: math.dist(self.agent_pos, w))
                wall_dist = math.dist(self.agent_pos, closest_wall)

                # compare with previous distance if available
                if hasattr(self, 'prev_wall_dist') and (self.prev_wall_dist is not None):
                    reward += (self.prev_wall_dist - wall_dist) * 0.2
                
                self.prev_wall_dist = wall_dist


        obs = self._get_obs()
        self.render()

        return obs, reward, done, truncated, {}


    def render(self, mode='human'):
        if not self.render_mode:
            return
        display_grid = self.maze.copy()
        ar, ac = self.agent_pos
        gr, gc = self.goal_pos
        k1r, k1c = self.key1
        k2r, k2c = self.key2
        l1r, l1c = self.locked_wall1
        l2r, l2c = self.locked_wall2
        display_grid[ar, ac] = 2
        display_grid[gr, gc] = 3
        display_grid[k1r, k1c] = 5
        display_grid[k2r, k2c] = 5
        display_grid[l1r, l1c] = 6
        display_grid[l2r, l2c] = 6
        for obstacle_pos in self.obstacle:
            display_grid[obstacle_pos] = 4
        


        cmap = mcolors.ListedColormap(['white', 'black', 'blue', 'green', 'red', 'yellow', 'blue'])
        bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5] 
        norm = mcolors.BoundaryNorm(bounds, cmap.N)

        self.ax.clear()
        self.ax.imshow(display_grid, cmap=cmap, norm=norm)
        self.ax.set_xticks([]); self.ax.set_yticks([])
        self.ax.set_title("Maze Render")
        self.fig.canvas.draw()
        plt.pause(0.01)
            
        
    def close(self):
        plt.ioff()
        plt.close(self.fig)

    def generate_maze(self):
        maze = np.array([
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 1, 0, 0, 0, 1, 0, 3, 0, 1, 0, 1, 0, 0, 0, 1],
            [1, 0, 1, 2, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 1, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1],
            [1, 1, 0, 2, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1],
            [1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 2, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 4, 1],
            [1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 4, 1],
            [1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1],
            [1, 3, 1, 0, 0, 0, 0, 0, 1, 0, 1, 2, 1, 1, 0, 1, 1],
            [1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 2, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1],
            [1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        ])
        return maze
    
    #obs get to see the maze, agent position, and target position
    def _get_obs(self):
        return {
            "grid": self.maze.copy(),
            "agent": np.array(self.agent_pos),
            "target": np.array(self.goal_pos),
        }
    
 

   
 
    
    
        

    

        




    
    
    

    