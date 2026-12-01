# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium

## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement

Implement the SARSA (State-Action-Reward-State-Action) reinforcement learning control algorithm using the Gymnasium FrozenLake-v1 environment.

The agent must learn an optimal policy by interacting with the environment and updating its Q-values based on the action actually selected in the next state.

The learned Q-table, state-value function, policy, average reward, and learning curve are used to evaluate the performance of the agent.



## Software Requirements
- Python 3.x
- Jupyter Notebook / Google Colab
- Gymnasium
- NumPy
- Matplotlib


## Environment Description

The environment used for this SARSA agent training is the FrozenLake-v1 from the Gymnasium library. Here's a breakdown of its characteristics:

- Grid World: It's a 4x4 grid where each cell represents a state.
- States: There are 16 states in total, indexed from 0 to 15.
- Start (S): State 0, typically at the top-left corner.
- Frozen (F): Safe frozen surfaces, where the agent can move.
- Hole (H): Dangerous holes. Stepping into a hole ends the episode, and the agent receives no reward.
- Goal (G): State 15, typically at the bottom-right corner. Reaching the goal ends the episode and provides a reward of +1.
- Actions: The agent can perform four discrete actions:
- 
0: Left

1: Down

2: Right

3: Up
- Slippery Surface (is_slippery=True): This is a crucial aspect of this environment. When is_slippery is set to True, the agent's actions are stochastic. This means that if the agent chooses to move in a certain direction, there's a chance (usually 1/3 for the intended direction and 1/3 for each of the two perpendicular directions) that it will slide to an adjacent tile instead of the intended one. This makes the environment more challenging and necessitates learning a robust policy that accounts for uncertainty.
- Reward Function:
+1 for reaching the Goal state (G).
0 for reaching any other state (Frozen or Hole).
- Episode Termination: An episode ends when the agent reaches the Goal, falls into a Hole, or exceeds a maximum number of steps (defined during training, max_steps_per_episode).


## Theory

SARSA stands for:

$$
S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}
$$

It updates the Q-value using the action actually selected in the next state.

The SARSA update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $A_{t+1}$ | Next action selected using the current policy |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |

---

## Epsilon-Greedy Policy

SARSA uses an epsilon-greedy policy for action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---


## Algorithm


1. Create the FrozenLake-v1 environment.

2. Initialize the Q-table with zeros.

3. Set the learning rate α.

4. Set the discount factor γ.

5. Initialize epsilon for the epsilon-greedy policy.

6. For every training episode:

- Reset the environment.
- Select the initial action using the epsilon-greedy policy.

7.For every step:

 Execute the selected action.
- Observe the next state and reward.
- If the episode has terminated, update the Q-value using the reward.
- Otherwise, select the next action using the epsilon-greedy policy.
- Apply the SARSA update rule.
- Move to the next state and action.

8. Decrease epsilon after each episode.

9. Repeat until all training episodes are completed.

10. Calculate the state-value function from the learned Q-table.

11. Extract the learned policy using the action with the highest Q-value for every state.

12. Calculate the average reward over the last 1000 episodes.

13. Plot the learning curve.
    
## Python Program

```
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Create environment
env = gym.make("FrozenLake-v1", is_slippery=False)

# Parameters
num_episodes = 10000
max_steps_per_episode = 100

alpha = 0.1
gamma = 0.99

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995

# Initialize Q-table
Q = np.zeros((env.observation_space.n, env.action_space.n))

episode_rewards = []
success_count = 0

# Epsilon-greedy action selection
def choose_action(state, epsilon):
    if np.random.random() < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(Q[state])

# SARSA Training
for episode in range(num_episodes):

    state, info = env.reset()
    action = choose_action(state, epsilon)

    total_reward = 0

    for step in range(max_steps_per_episode):

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        if done:
            target = reward
            next_action = None
        else:
            next_action = choose_action(next_state, epsilon)
            target = reward + gamma * Q[next_state, next_action]

        # SARSA update
        Q[state, action] += alpha * (target - Q[state, action])

        total_reward += reward

        if terminated and reward == 1:
            success_count += 1

        if done:
            break

        state = next_state
        action = next_action

    episode_rewards.append(total_reward)

    # Variable epsilon decay
    epsilon = max(epsilon_min, epsilon * epsilon_decay)


# Calculate state values and policy
state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)

# Display Q-table
print("\nQ-Table:")
print(np.round(Q, 3))

# Display state values
print("\nState Value Function:")
print(np.round(state_values.reshape(4, 4), 3))

# Display learned policy
actions = ['←', '↓', '→', '↑']

print("\nLearned Policy:")
for i in range(4):
    for j in range(4):
        state = i * 4 + j

        if state == 0:
            print('S', end='  ')
        elif state == 15:
            print('G', end='  ')
        elif state in [5, 7, 11, 12]:
            print('H', end='  ')
        else:
            print(actions[learned_policy[state]], end='  ')

    print()

# Calculate average reward
print("Name:NITHISH S")
print("Reg no:212224240105")
print("\nTotal Successful Episodes:", success_count)
print("Final Epsilon:", epsilon)
print("Average Reward:", np.mean(episode_rewards))

# Plot learning graph
print("Name:NITHISH S")
print("Reg no:212224240105")
window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode='valid'
)

plt.plot(moving_average)
plt.xlabel("Episodes")
plt.ylabel("Average Reward")
plt.title("SARSA Learning Curve")
plt.grid()
plt.show()

env.close()

```

---

## Output
<img width="386" height="695" alt="{A45F8048-B23A-4482-859F-CB3B88558C70}" src="https://github.com/user-attachments/assets/41ab8d25-50df-4247-961d-73362c212eec" />


<img width="778" height="691" alt="{9F21EBB2-EDC2-4C90-8DB7-C73A76E46785}" src="https://github.com/user-attachments/assets/d40f7f1c-03db-40a5-ae86-74ac1bd82a0c" />


---

## Result
The SARSA control algorithm was successfully implemented using the Gymnasium FrozenLake-v1 environment.The agent learned an action-value function using the SARSA update rule and an epsilon-greedy policy. The learned Q-table was used to obtain the state-value function and the best action for each state. The training results demonstrate that the agent can learn a policy for navigating the FrozenLake environment and reaching the goal while avoiding undesirable states.

---

## Inference
From this experiment, it can be inferred that SARSA is an on-policy reinforcement learning algorithm that learns from the actions actually selected by the agent.Initially, the Q-table contains zero values because the agent has no prior knowledge of the environment. During training, the Q-values are gradually updated based on the rewards received from the environment.The epsilon-greedy strategy helps the agent balance exploration and exploitation. At the beginning of training, a high epsilon value encourages exploration of different actions. As epsilon decreases, the agent increasingly selects actions with higher Q-values.The final Q-table represents the learned action values, while the state-value function represents the estimated value of each state. The learned policy selects the action with the highest Q-value for each state.Therefore, the experiment demonstrates that SARSA can learn an effective control policy through repeated interaction with an environment without being explicitly given the correct path to the goal.


```
---

