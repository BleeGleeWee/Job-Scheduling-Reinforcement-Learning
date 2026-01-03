import gymnasium as gym
import numpy as np
from gymnasium import spaces

class JobSchedulingEnv(gym.Env):
    """
    Custom Environment for Job Scheduling.
    Goal: Minimize the makespan (time when the last machine finishes).
    """
    def __init__(self, num_machines=3, num_jobs=20):
        super(JobSchedulingEnv, self).__init__()
        
        self.num_machines = num_machines
        self.num_jobs = num_jobs
        
        self.action_space = spaces.Discrete(self.num_machines)

        self.observation_space = spaces.Box(
            low=0, high=5000, shape=(self.num_machines + 1,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.jobs = np.random.randint(1, 11, size=self.num_jobs)
        
        self.machine_loads = np.zeros(self.num_machines, dtype=np.float32)
        
        self.current_job_idx = 0
        
        return self._get_obs(), {}

    def _get_obs(self):
        if self.current_job_idx < self.num_jobs:
            next_job_size = self.jobs[self.current_job_idx]
        else:
            next_job_size = 0.0
            
        return np.append(self.machine_loads, next_job_size).astype(np.float32)

    def step(self, action):
        job_size = self.jobs[self.current_job_idx]
        self.machine_loads[action] += job_size
        
        self.current_job_idx += 1
        
        terminated = (self.current_job_idx >= self.num_jobs)
        
        reward = 0
        if terminated:
            makespan = np.max(self.machine_loads)
            reward = -makespan
            
        return self._get_obs(), reward, terminated, False, {}

    def render(self):
        print(f"Job {self.current_job_idx}/{self.num_jobs} | Loads: {self.machine_loads}")