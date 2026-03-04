from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("D:/Desktop/house_price_app/house_price_model.pkl")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        inputs = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT']
        input_values = [float(request.form[i]) for i in inputs]

        # Create DataFrame
        X = pd.DataFrame([input_values], columns=inputs)

        # Feature engineering
        X['RM_LSTAT'] = X['RM'] * X['LSTAT']
        X['DIS_NOX'] = X['DIS'] * X['NOX']
        X['TAX_RAD'] = X['TAX'] / (X['RAD'] + 1)
        X['PTRATIO_B'] = X['PTRATIO'] / (X['B'] + 1)

        X['RM2'] = X['RM']**2
        X['LSTAT2'] = X['LSTAT']**2
        X['NOX2'] = X['NOX']**2

        X['CRIM_log'] = np.log1p(X['CRIM'])
        X['TAX_log'] = np.log1p(X['TAX'])
        X['LSTAT_log'] = np.log1p(X['LSTAT'])

        # Predict
        prediction = model.predict(X)[0]
        prediction = round(prediction, 2)

        return render_template('result.html', prediction=prediction)
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    app.run(debug=True)
