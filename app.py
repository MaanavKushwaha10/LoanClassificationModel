import os
import pickle as pkl
import pandas as pd
from flask import Flask, request, render_template

app = Flask(__name__)

# Load your Scikit-Learn Pipeline model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
with open(MODEL_PATH, 'rb') as file:
    model_pipeline = pkl.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract individual form values matching your dataset column features
        # Note: 'request.form.get()' retrieves strings, which we cast to the proper types
        form_data = {
            "person_age": float(request.form.get("person_age")),
            "person_gender": str(request.form.get("person_gender")),
            "person_education": str(request.form.get("person_education")),
            "person_income": float(request.form.get("person_income")),
            "person_emp_exp": int(request.form.get("person_emp_exp")),
            "person_home_ownership": str(request.form.get("person_home_ownership")),
            "loan_amnt": float(request.form.get("loan_amnt")),
            "loan_intent": str(request.form.get("loan_intent")),
            "loan_int_rate": float(request.form.get("loan_int_rate")),
            "loan_percent_income": float(request.form.get("loan_percent_income")),
            "cb_person_cred_hist_length": float(request.form.get("cb_person_cred_hist_length")),
            "credit_score": int(request.form.get("credit_score")),
            "previous_loan_defaults_on_file": str(request.form.get("previous_loan_defaults_on_file"))
        }
        
        # Convert the dictionary into a 1-row Pandas DataFrame
        # This keeps the precise column names your ColumnTransformer/Pipeline needs!
        input_df = pd.DataFrame([form_data])
        
        # Make prediction using the pipeline steps (OHE -> Scaling -> Random Forest Classifier)
        prediction = model_pipeline.predict(input_df)[0]
        
        # Map the binary target (0 or 1) back to the correct context labels
        output = 'Loan Approved' if int(prediction) == 1 else 'Loan Rejected'
        
        return render_template('index.html', prediction_text=f'Prediction: {output}')
        
    except Exception as e:
        # If an input is empty or invalid, display the error directly on your page
        return render_template('index.html', prediction_text=f'Error handling inputs: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)