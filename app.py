from flask import Flask, render_template, request
import pickle
import pandas as pd

# =========================================
# LOAD MODEL AND COLUMNS
# =========================================

model = pickle.load(open("model.pkl", "rb"))

columns = pickle.load(open("columns.pkl", "rb"))

# =========================================
# CREATE FLASK APP
# =========================================

app = Flask(__name__)

# =========================================
# HOME PAGE
# =========================================

@app.route('/')
def home():
    return render_template('index.html')

# =========================================
# PREDICTION
# =========================================

@app.route('/predict', methods=['POST'])
def predict():

    # Get user inputs
    rainfall = float(request.form['rainfall'])

    area = float(request.form['area'])

    crop = request.form['crop']

    # Create empty dataframe
    input_data = pd.DataFrame(columns=columns)

    # Fill all values with 0
    input_data.loc[0] = 0

    # Set rainfall and area
    input_data['Rainfall'] = rainfall
    input_data['Area'] = area

    # Set crop column
    crop_column = f"Crop_{crop}"

    if crop_column in input_data.columns:
        input_data[crop_column] = 1

    # Predict
    prediction = model.predict(input_data)[0]

    return render_template(
        'index.html',
        prediction_text=f'Predicted Yield: {prediction:.2f}'
    )

# =========================================
# RUN APP
# =========================================

if __name__ == "__main__":
    app.run()