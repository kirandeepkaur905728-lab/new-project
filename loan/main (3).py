from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load('linear_model.lb')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict')
def project():
    return render_template('project.html')


@app.route('/predict', methods=['POST', 'GET'])
def predict():

    if request.method == 'POST':

        person_age = int(request.form['person_age'])
        person_gender = request.form['person_gender']
        person_education = request.form['person_education']
        person_income = int(request.form['person_income'])
        person_emp_exp = int(request.form['person_emp_exp'])
        person_home_ownership = request.form['person_home_ownership']
        loan_amnt = int(request.form['loan_amnt'])
        loan_intent = request.form['loan_intent']
        loan_int_rate = float(request.form['loan_int_rate'])
        credit_score = int(request.form['credit_score'])
        previous_default = request.form['previous_loan_defaults_on_file']

        # Encoding dictionaries

        gender_dict = {
            "Male": 0,
            "Female": 1
        }

        education_dict = {
            "High School": 0,
            "Bachelor": 1,
            "Master": 2,
            "PhD": 3
        }

        home_dict = {
            "Rent": 0,
            "Own": 1,
            "Mortgage": 2,
            "Other": 3
        }

        intent_dict = {
            "Personal": 0,
            "Education": 1,
            "Medical": 2,
            "Home Improvement": 3,
            "Business": 4
        }

        default_dict = {
            "No": 0,
            "Yes": 1
        }

        person_gender = gender_dict[person_gender]
        person_education = education_dict[person_education]
        person_home_ownership = home_dict[person_home_ownership]
        loan_intent = intent_dict[loan_intent]
        previous_default = default_dict[previous_default]

        print("labels:", person_age, person_gender, person_education, person_income,
              person_emp_exp, person_home_ownership, loan_amnt,
              loan_intent, loan_int_rate, credit_score, previous_default)

        labels = [[person_age, person_gender, person_education, person_income,
                   person_emp_exp, person_home_ownership, loan_amnt,
                   loan_intent, loan_int_rate, credit_score, previous_default]]

        pred = model.predict(labels)

        print("output:", pred)

        if pred[0] == 1:
            result = "Loan Approved"
        else:
            result = "Loan Rejected"

        return render_template('project.html', prediction=result)


if __name__ == '__main__':
    app.run(debug=True)