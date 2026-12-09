# PSU AI-572 Reinforcement Learning - Final Project

By leveraging the principles and techniques of Reinforcement Learning (RL) that you learn in this course, you will be able to perform the following:
- Define the research/business goal.
- Discuss the mathematical foundations and the algorithm(s) that will be used to address the research/business goal.  (Also, discuss the dataset(s) used if any).
- Discuss how you plan to evaluate the performance of the algorithm.
- Develop the Python scripts, execute them, and document the results. Python script should be submitted as a Jupyter notebook file.
- [AI 572 - Final Project.pdf](https://github.com/user-attachments/files/30917038/AI.572.-.Final.Project.pdf)


**Research Goal**
- The goal of this project is to design and implement the Taxi Game utilizing the Gymnasium environment to benchmark the performance of different Reinforcement Learning algorithms in solving a discrete grid-world problem.

**Business Goal**
- The Taxi Game is a simplified version of real-world applications like Uber or Lyft. The business goal of this project is to determine the most effective solution to reduce operational costs and improve customer experience by maximizing operational efficiency and minimizing routing failures.

**Taxi Game Environment**
- Taxi is a grid world-based game in Gymnasium. In this game, the taxi navigates through the 5x5 discrete grid map bounded by walls to pick up and drop off a passenger. The pick-up and drop-off locations are designated at four locations Red, Green, Yellow, and Blue.
- In this game, the taxi is the agent. It will learn and navigate the route, pick up, and drop off the passenger at the correct location.
- The taxi has 6 available actions: move down, move up, move right, move left, pickup passenger, drop off passenger.
- The state space represents the position of the taxi, the passenger location, and the destination location. There are 25 possible locations for the taxi (5x5 grid), 5 possible locations for the passenger (including 4 destinations and when the passenger is inside the taxi), and 4 destinations. Together, they form 500 states.
- The initial state is randomly generated with the passenger located outside of the taxi and not at the destination. The location of the taxi can be anywhere on the grid.
- The goal of the game is to move the taxi to the passenger’s current location, pick the passenger up, then drop off the passenger at the destination. Once the drop off at the right destination is complete, the game reaches terminal state.
- Will be using 300 step limit for each game.
- Rewards:
  - **-1**: per step unless another reward is triggered
  - **+20**: pickup/drop off passenger correctly
  - **-10**: pickup/drop off passenger at wrong location

**Algorithms to Compare**
- Will be playing the Taxi Game using 3 different reinforcement learning Algorithms:
  - Q-Learning
  - Q Actor Critic
  - Dyna-Q
- Each algorithm will be run multiple times with different hyper-tuned parameters:
  - Learning Rate
  - Discount Factor
  - Epsilon Decay Rate
  - Planning Steps (Dyna-Q only)
- From there, the best result (determined by the greatest average cumulative reward) will be selected for that algorithm.
- The best results for each algorithm will be plotted together on the same graphs for the below performance related metrics:
  - Average Cumulative Reward
  - Learning Curve
  - Average Steps per Episode
  - Success Rate
  - Illegal Pickup/Dropoff Rate
  - Training Time 

## To run locally
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

```bash
python /Users/christopherallen/Desktop/Projects/ai-572-final-project/q-learning.py
```

```bash
python /Users/christopherallen/Desktop/Projects/ai-572-final-project/q-actor-critic.py
```

```bash
python /Users/christopherallen/Desktop/Projects/ai-572-final-project/dnq.py
```


```bash
python /Users/christopherallen/Desktop/Projects/ai-572-final-project/app.py
```


## Execution/Visualization

### Q-Learning
- Performed hyper-parameter tuning for learning rate (alpha), discount factor (gamma), and epsilon decay rate
- Hyper-parameter Combinations
  - Alpha: [0.1, 0.3, 0.5]
  - Gamma: [0.90, 0.95, 0.99]
  - Epsilon Decay Rate: [0.995, 0.999]

### Q Actor-Critic
- Performed hyper-parameter tuning for actor/critic learning rate (alpha), discount factor (gamma), and epsilon decay rate
- Hyper-parameter Combinations
  - Actor Alpha: [0.01, 0.03]
  - Critic Alpha: [0.1, 0.3]
  - Gamma: [0.95, 0.99]
  - Epsilon Decay Rate: [0.995, 0.999]

### Dyna-Q (DNQ)
- Performed hyper-parameter tuning for learning rate (alpha), discount factor (gamma), epsilon decay rate, and planning steps (number of learning updates that occur after each real environment interaction)
- Hyper-parameter Combinations
  - Alpha: [0.1, 0.3]
  - Gamma: [0.95, 0.99]
  - Epsilon Decay Rate: [0.995, 0.999]
  - Planning Steps: [5, 20]

## Algorithm Best Run Comparison
- <img width="1053" height="908" alt="Screenshot 2026-08-10 at 5 05 52 PM" src="https://github.com/user-attachments/assets/5f8caf85-e23f-4746-9cb5-7c950950d2e2" />
- <img width="359" height="598" alt="Screenshot 2026-08-10 at 5 06 02 PM" src="https://github.com/user-attachments/assets/375352f2-663f-4b29-ae97-65479dd37d7d" />
- <img width="998" height="599" alt="Screenshot 2026-08-10 at 5 04 29 PM" src="https://github.com/user-attachments/assets/97cae9f6-02b9-43c6-8571-9cb81ef041d0" />
- <img width="998" height="598" alt="Screenshot 2026-08-10 at 5 04 40 PM" src="https://github.com/user-attachments/assets/e77b898f-cad1-4102-b517-f5987485a492" />
- <img width="999" height="594" alt="Screenshot 2026-08-10 at 5 04 54 PM" src="https://github.com/user-attachments/assets/c387e730-15a2-40f6-91f7-b56c73badbb3" />
- <img width="997" height="597" alt="Screenshot 2026-08-10 at 5 05 02 PM" src="https://github.com/user-attachments/assets/6d668a7d-492d-4a4d-bd31-cc83bea632ed" />
- <img width="996" height="597" alt="Screenshot 2026-08-10 at 5 05 11 PM" src="https://github.com/user-attachments/assets/d8c92514-78dc-48e6-bf1d-06ebc2ac22d3" />
- <img width="798" height="597" alt="Screenshot 2026-08-10 at 5 05 20 PM" src="https://github.com/user-attachments/assets/6ab652e6-b902-4387-b4f8-094ab7e47c2f" />



























