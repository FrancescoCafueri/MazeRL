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



class StaticMazeEnv(gym.Env):
    def __init__(self):
        super().__init__()

        

        self.maze = self.generate_maze()  # generate the maze using mazelib

        self.visited = set()  # to keep track of visited cells

        self.n_rows, self.n_columns = self.maze.shape

        self.min_goal_dist = 8  # minimum distance between start and goal
        #self.max_goal_dist = 6
        

        self.start_pos = (1, 1)
        self.goal_pos = (8, 14)
        
        self.agent_pos = self.start_pos
        self.obstacle =  list(zip(*np.where(self.maze == 2)))


        self.render_mode = True  # set to True if you want to render the environment
        if self.render_mode:
            self.fig, self.ax = plt.subplots()

        

        self.observation_space = spaces.Dict({

            "grid":   spaces.Box(low=0, high=1,  shape=(self.n_rows, self.n_columns), dtype=np.int8),
            "agent":  spaces.MultiDiscrete([self.n_rows, self.n_columns]),
            "target": spaces.MultiDiscrete([self.n_rows, self.n_columns]),
        })

        self.max_step = 150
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
        

        self.visites = set()  # reset visited cells
        self.step_count = 0

        
    
        
        self.agent_pos = self.start_pos
        
        
        obs = self._get_obs()

        return obs, {}

    def step(self, action):
        
        self.step_count += 1
        
        if self.step_count >= self.max_step:
            return self._get_obs(), -0.4, False, True, {}

        direction = self._action_to_direction[action]
        new_pos = (self.agent_pos[0] + direction[0],
                    self.agent_pos[1] + direction[1])

        reward = -0.5
        truncated = False

        
        moved = False
        if (0 <= new_pos[0] < self.n_rows and
            0 <= new_pos[1] < self.n_columns and
            (self.maze[new_pos[0]][new_pos[1]] == 0 or self.maze[new_pos[0]][new_pos[1]] == 2)):
            self.agent_pos = new_pos
            moved = True
        else:
            reward = -1

        

        #check if agent_pos is in the obstacle list
        if tuple(self.agent_pos) in self.obstacle:
            reward = -5.0
            truncated = False

        done = False
        if moved and np.array_equal(self.agent_pos, self.goal_pos):
            reward = 100
            done = True

        '''if moved and self.agent_pos not in self.visited:
            self.visited.add(self.agent_pos)
            reward += 0.1'''
        
        obs = self._get_obs()
        self.render()

        return obs, reward, done, truncated, {}


    def render(self, mode='human'):
        if not self.render_mode:
            return
        display_grid = self.maze.copy()
        ar, ac = self.agent_pos
        gr, gc = self.goal_pos
        display_grid[ar, ac] = 2
        display_grid[gr, gc] = 3
        for obstacle_pos in self.obstacle:
            display_grid[obstacle_pos] = 4
        


        cmap = mcolors.ListedColormap(['white', 'black', 'blue', 'green', 'red'])
        bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5] 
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
            [1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1],
            [1, 0, 1, 2, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 1, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1],
            [1, 1, 0, 2, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1],
            [1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 2, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1],
            [1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0, 1],
            [1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1],
            [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 2, 1, 1, 0, 1, 1],
            [1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 2, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1],
            [1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        ])
        return maze
    
    #obs get to see the maze, agent position, and target position
    def _get_obs(self):
        return {
            "grid": self.maze,
            "agent": self.agent_pos,
            "target": self.goal_pos
        }
    
 

   
 
    
    
        

    

        




    
    
    

    