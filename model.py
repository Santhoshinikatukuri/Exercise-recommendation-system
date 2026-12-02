import numpy as np
import pandas as pd

gym_data = pd.read_csv('megaGymDataset.csv', encoding='latin1')

class QLearningExerciseRecommender:
    def __init__(self, actions, states, alpha=0.1, gamma=0.9, epsilon=0.2):
        # Setup action and state spaces
        self.actions = actions
        self.states = ['_'.join([str(s) if pd.notnull(s) else 'None' for s in state]) for state in states]
        self.q_table = pd.DataFrame(np.random.rand(len(self.states), len(self.actions)), index=self.states, columns=self.actions)
        
        # Parameters
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def choose_action(self, state):
    	# Format the state as a string for indexing in q_table
    	state_str = '_'.join([str(s) if pd.notnull(s) else 'None' for s in state])
    
    	# First, attempt to find actions matching the exact state criteria
    	relevant_actions = [action for action in self.actions if (gym_data[gym_data['Title'] == action]['BodyPart'].values[0] == state[1] and gym_data[gym_data['Title'] == action]['Equipment'].values[0] == state[2] and gym_data[gym_data['Title'] == action]['Level'].values[0] == state[0])]
    
    	# If no relevant actions with specified equipment, fallback to 'Body' equipment
    	if not relevant_actions:
            relevant_actions = [action for action in self.actions if (gym_data[gym_data['Title'] == action]['BodyPart'].values[0] == state[1] and gym_data[gym_data['Title'] == action]['Equipment'].values[0] == "Body Only" and gym_data[gym_data['Title'] == action]['Level'].values[0] == state[0])]
    
    	# If no actions match either criteria, default to all actions to prevent errors
    	if not relevant_actions:
            relevant_actions = self.actions

    	# Ensure the state exists in the Q-table; if not, add it with default values
    	if state_str not in self.q_table.index:
           self.q_table = pd.concat([self.q_table, pd.DataFrame(0, index=[state_str], columns=self.actions)])

    	# Filter Q-values for only the relevant actions
    	q_values = self.q_table.loc[state_str, relevant_actions]

    	# Choose the action with the maximum Q-value among the relevant actions
    	return q_values.idxmax()

    def update_q_table(self, state, action, reward, next_state):
        # Ensure both states are in string format and in Q-table index
        state_str = '_'.join([str(s) if pd.notnull(s) else 'None' for s in state])
        next_state_str = '_'.join([str(s) if pd.notnull(s) else 'None' for s in next_state])

        if state_str not in self.q_table.index:
            self.q_table.loc[state_str] = np.random.rand(len(self.actions))
        if next_state_str not in self.q_table.index:
            self.q_table.loc[next_state_str] = np.random.rand(len(self.actions))

        # Calculate Q-value update
        current_q_value = self.q_table.loc[state_str, action]
        max_next_q_value = self.q_table.loc[next_state_str].max()
        new_q_value = current_q_value + self.alpha * (reward + self.gamma * max_next_q_value - current_q_value)
        
        # Update Q-table
        self.q_table.loc[state_str, action] = new_q_value
