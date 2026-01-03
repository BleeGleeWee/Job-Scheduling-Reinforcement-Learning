# RL-Job-Scheduler: Optimizing Efficiency with PPO
---
## 📌 Project Overview
This project implements a **Deep Reinforcement Learning (DRL)** solution to solve the Job Scheduling Problem. The objective is to minimize the "makespan" (total time required to complete all jobs) by intelligently assigning incoming jobs to available compute resources.

Using **Stable Baselines3**, I trained a **Proximal Policy Optimization (PPO)** agent within a custom OpenAI Gym environment. The agent successfully learned to balance workloads across machines, achieving performance superior to random assignment and marginally outperforming a standard "Greedy" (Shortest Job First) heuristic.

## 🚀 Key Features
* **Custom Gym Environment:** Simulates a dynamic job queue with variable job durations and multiple machine agents.
* **Intelligent Agent (PPO):** Learns load-balancing strategies to minimize idle time and prevent bottlenecks.
* **Baseline Comparison:** rigorous evaluation against "Greedy" and "Random" algorithms across 50 test episodes.
* **Visual Analytics:** Automated generation of performance plots, stability analysis, and load distribution heatmaps.

## 🛠️ Technologies Used
* **Language:** Python 3.x
* **RL Framework:** Stable Baselines3 (PPO Algorithm), Gymnasium (Environment)
* **Data Processing:** NumPy
* **Visualization:** Matplotlib

## 📂 Project Structure
```text
Job-Scheduling-Reinforcement-Learning/
├── job_env.py            # Custom Gym environment simulating the job queue
├── train.py              # Script to configure and train the PPO agent
├── evaluate.py           # Evaluation script comparing AI vs. Baselines
├── generate_visuals.py   # Helper script to generate analysis plots
├── models/               # Saved trained models
└── README.md             # Project documentation

```
---
## ⚙️ Installation & Usage

### 1. Prerequisites


```bash
pip install gymnasium stable-baselines3 shimmy matplotlib numpy

```

### 2. Training the Agent


```bash
python train.py

```

### 3. Evaluating Performance

```bash
python evaluate.py

```
---
## 📊 Performance Results

The model was evaluated over 50 episodes with random job distributions. The RL Agent demonstrated exceptional efficiency, matching and slightly exceeding the performance of the deterministic Greedy algorithm.

| Algorithm | Average Makespan (Lower is Better) | Performance |
| --- | --- | --- |
| **RL Agent (PPO)** | **39.08** | 🏆 **Best** |
| Greedy Baseline | 39.14 | Competitive |
| Random Agent | 50.96 | Baseline |

### Analysis of Results

* **Efficiency:** The PPO agent achieved a **~23% improvement** over the Random scheduler.
* **Stability:** As seen in `2_Stability_Analysis.png`, the AI agent (Blue line) consistently tracks the optimal path, avoiding the high latency spikes seen in the Random approach (Gray line).
* **Load Balancing:** The agent learned to distribute work evenly. In a sample episode (`3_Load_Balancing.png`), the loads were distributed as **[39, 39, 44]**, demonstrating the agent's ability to prevent any single machine from becoming a significant bottleneck.
---
