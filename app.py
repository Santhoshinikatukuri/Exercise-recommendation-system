from flask import Flask, render_template, request, redirect, url_for
from model import QLearningExerciseRecommender
import pandas as pd

app = Flask(__name__)

# Load dataset
gym_data = pd.read_csv('megaGymDataset.csv', encoding='latin1')

# Define states and actions
states = gym_data[['Level', 'BodyPart', 'Equipment']].drop_duplicates().apply(lambda x: tuple(x), axis=1).tolist()

actions = gym_data['Title'].unique().tolist()

# Initialize Q-learning agent
q_learning_agent = QLearningExerciseRecommender(actions, states)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/recommendation', methods=['GET', 'POST'])
def recommendation():
    if request.method == 'POST':
        body_part = request.form['body_part']
        equipment = request.form['equipment']
        level = request.form['level']
        
        # Current user state
        state = (level, body_part, equipment)
        
        # Recommend exercise
        recommended_exercise = q_learning_agent.choose_action(state)
        
        return redirect(url_for('description', exercise=recommended_exercise))
    
    body_parts = gym_data['BodyPart'].dropna().unique().tolist()
    equipments = gym_data['Equipment'].dropna().unique().tolist()
    levels = gym_data['Level'].dropna().unique().tolist()
    
    return render_template('recommendation.html', body_parts=body_parts, equipments=equipments, levels=levels)

@app.route('/description/<exercise>', methods=['GET', 'POST'])
def description(exercise):
    exercise_details = gym_data[gym_data['Title'] == exercise].iloc[0]
    
    if request.method == 'POST':
        # Reward feedback (assuming "like" button gives reward 1, "dislike" gives reward -1)
        reward = int(request.form['feedback'])
        state = (exercise_details['Level'], exercise_details['BodyPart'], exercise_details['Equipment'])
        q_learning_agent.update_q_table(state, exercise, reward, state)
        
        return redirect(url_for('home'))
    
    return render_template('description.html', details=exercise_details)

if __name__ == '__main__':
    app.run(debug=True)
