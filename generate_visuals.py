import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from job_env import JobSchedulingEnv

def run_greedy(jobs, num_machines):
    loads = np.zeros(num_machines)
    for j in jobs:
        loads[np.argmin(loads)] += j
    return np.max(loads)

def run_random(jobs, num_machines):
    loads = np.zeros(num_machines)
    for j in jobs:
        loads[np.random.randint(0, num_machines)] += j
    return np.max(loads)

def generate_assets():
    print("Generating visual assets for submission...")
    env = JobSchedulingEnv(num_machines=3, num_jobs=20)
    model = PPO.load("models/ppo_scheduler") 

    num_episodes = 50
    ai_scores = []
    greedy_scores = []
    random_scores = []
    
    demo_jobs = None
    demo_ai_loads = None

    for i in range(num_episodes):
        obs, _ = env.reset()
        current_jobs = env.jobs.copy()
        
        if i == 0: demo_jobs = current_jobs # Save for Plot 3
        
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)
        
        ai_makespan = np.max(env.machine_loads)
        ai_scores.append(ai_makespan)
        
        if i == 0: demo_ai_loads = env.machine_loads.copy() # Save for Plot 3

        greedy_scores.append(run_greedy(current_jobs, env.num_machines))
        random_scores.append(run_random(current_jobs, env.num_machines))

    plt.figure(figsize=(10, 6))
    means = [np.mean(random_scores), np.mean(ai_scores), np.mean(greedy_scores)]
    labels = ['Random Agent', 'Our RL Agent (PPO)', 'Greedy Baseline']
    colors = ['#bdc3c7', '#3498db', '#2ecc71']
    
    bars = plt.bar(labels, means, color=colors)
    plt.title("Average Makespan (Lower is Better)", fontsize=14)
    plt.ylabel("Time Units")
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.1f}', ha='center', va='bottom')
    
    plt.savefig("1_Performance_Comparison.png")
    print("Saved 1_Performance_Comparison.png")

    plt.figure(figsize=(10, 6))
    plt.plot(random_scores, label='Random', alpha=0.3, color='gray', linestyle='--')
    plt.plot(ai_scores, label='RL Agent', color='blue', linewidth=2)
    plt.plot(greedy_scores, label='Greedy', color='green', linewidth=2, linestyle=':')
    plt.title("Agent Stability Over 50 Episodes", fontsize=14)
    plt.xlabel("Episode ID")
    plt.ylabel("Makespan (Total Time)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("2_Stability_Analysis.png")
    print("Saved 2_Stability_Analysis.png")

    plt.figure(figsize=(8, 6))
    machines = ['Machine 1', 'Machine 2', 'Machine 3']
    plt.bar(machines, demo_ai_loads, color=['#e74c3c', '#f1c40f', '#8e44ad'])
    plt.title(f"Load Balancing (Episode 1)\nTotal Jobs: {len(demo_jobs)}", fontsize=14)
    plt.ylabel("Total Workload Assigned")
    plt.ylim(0, max(demo_ai_loads) * 1.2)
    
    for i, v in enumerate(demo_ai_loads):
        plt.text(i, v + 1, str(int(v)), ha='center')
        
    plt.savefig("3_Load_Balancing.png")
    print("Saved 3_Load_Balancing.png")

    plt.figure(figsize=(8, 6))
    plt.hist(demo_jobs, bins=range(1, 12), color='#9b59b6', edgecolor='black', alpha=0.7)
    plt.title("Input Job Size Distribution", fontsize=14)
    plt.xlabel("Job Duration (Time Units)")
    plt.ylabel("Frequency")
    plt.xticks(range(1, 11))
    plt.grid(axis='y', alpha=0.5)
    plt.savefig("4_Job_Distribution.png")
    print("Saved 4_Job_Distribution.png")

if __name__ == "__main__":
    generate_assets()