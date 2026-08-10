# PSU AI-572 Final Project

By leveraging the principles and techniques of Reinforcement Learning (RL) that you learn in this course, you will be able to perform the following:
- Define the research/business goal.
- Discuss the mathematical foundations and the algorithm(s) that will be used to address the research/business goal.  (Also, discuss the dataset(s) used if any).
- Discuss how you plan to evaluate the performance of the algorithm.
- Develop the Python scripts, execute them, and document the results. Python script should be submitted as a Jupyter notebook file.
- Finalize the project report and create a 20-minute video presentation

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
- 

### Q Actor-Critic
- 

### Dyna-Q (DNQ)

## Algorithm Best Run Comparison
- <img width="361" height="600" alt="Screenshot 2026-08-10 at 3 58 42 PM" src="https://github.com/user-attachments/assets/b3f03703-e723-4109-8c54-aff78e123d87" />
- <img width="998" height="657" alt="Screenshot 2026-08-10 at 3 52 16 PM" src="https://github.com/user-attachments/assets/6e5916ec-df6d-4f02-ab04-07096b420c02" />
- <img width="997" height="658" alt="Screenshot 2026-08-10 at 3 52 34 PM" src="https://github.com/user-attachments/assets/b10fe0a3-3676-4a42-a848-1861066125dd" />
- <img width="996" height="661" alt="Screenshot 2026-08-10 at 3 52 36 PM" src="https://github.com/user-attachments/assets/450b48c8-2fd5-42d8-adb8-b390783478bc" />
- <img width="997" height="663" alt="Screenshot 2026-08-10 at 3 52 50 PM" src="https://github.com/user-attachments/assets/0008e48e-63f9-4802-b0ef-20fbbe3ed6a6" />
- <img width="1000" height="664" alt="Screenshot 2026-08-10 at 3 52 58 PM" src="https://github.com/user-attachments/assets/03412e0d-7c34-4406-ae86-f968e75ff333" />
- <img width="799" height="658" alt="Screenshot 2026-08-10 at 3 53 06 PM" src="https://github.com/user-attachments/assets/17d5a579-0625-4336-a0eb-dc374cfcfd7b" />



















