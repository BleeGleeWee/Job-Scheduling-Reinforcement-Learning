import os
from stable_baselines3 import PPO
from job_env import JobSchedulingEnv

env = JobSchedulingEnv(num_machines=3, num_jobs=20)

model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003)

print("------------------------------------------------")
print("STARTING TRAINING... (This may take a minute)")
print("------------------------------------------------")

model.learn(total_timesteps=50000)

print("------------------------------------------------")
print("TRAINING COMPLETE.")
print("------------------------------------------------")

model_path = "models/ppo_scheduler"
os.makedirs("models", exist_ok=True)
model.save(model_path)
print(f"Model saved to {model_path}.zip")