import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from job_env import JobSchedulingEnv

def run_greedy_scheduler(jobs, num_machines):
    machine_loads = np.zeros(num_machines)
    for job in jobs:
        min_machine = np.argmin(machine_loads)
        machine_loads[min_machine] += job
    return np.max(machine_loads) # Return Makespan

def run_random_scheduler(jobs, num_machines):
    machine_loads = np.zeros(num_machines)
    for job in jobs:
        random_machine = np.random.randint(0, num_machines)
        machine_loads[random_machine] += job
    return np.max(machine_loads)

def evaluate():
    env = JobSchedulingEnv(num_machines=3, num_jobs=20)
    model = PPO.load("models/ppo_scheduler")
    
    num_test_episodes = 50
    ai_makespans = []
    greedy_makespans = []
    random_makespans = []
    
    print(f"Running comparison on {num_test_episodes} episodes...")

    for _ in range(num_test_episodes):
        obs, _ = env.reset()
        current_jobs = env.jobs.copy()
        
        done = False
        ai_env_loads = np.zeros(env.num_machines)
        curr_obs = obs
        
        while not done:
            action, _ = model.predict(curr_obs, deterministic=True)
            curr_obs, reward, done, truncated, info = env.step(action)
            
            if done:
                ai_makespan = np.max(env.machine_loads)
                ai_makespans.append(ai_makespan)

        greedy_val = run_greedy_scheduler(current_jobs, env.num_machines)
        greedy_makespans.append(greedy_val)
        
        random_val = run_random_scheduler(current_jobs, env.num_machines)
        random_makespans.append(random_val)

    avg_ai = np.mean(ai_makespans)
    avg_greedy = np.mean(greedy_makespans)
    avg_random = np.mean(random_makespans)
    
    print(f"\nResults (Average Makespan - Lower is Better):")
    print(f"AI Agent: {avg_ai:.2f}")
    print(f"Greedy Baseline: {avg_greedy:.2f}")
    print(f"Random: {avg_random:.2f}")
    
    plt.figure(figsize=(10, 6))
    algorithms = ['Random', 'RL Agent (PPO)', 'Greedy (Baseline)']
    means = [avg_random, avg_ai, avg_greedy]
    colors = ['gray', 'blue', 'green']
    
    bars = plt.bar(algorithms, means, color=colors)
    plt.ylabel('Average Makespan (Lower is Better)')
    plt.title('Performance Comparison: RL Agent vs Baselines')
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, round(yval, 2), ha='center', va='bottom')
        
    plt.savefig("performance_comparison.png")
    print("Plot saved as 'performance_comparison.png'")
    plt.show()

if __name__ == "__main__":
    evaluate()