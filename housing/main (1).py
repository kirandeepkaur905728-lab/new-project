from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('linear_model.lb')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/history')
def history():
    return render_template('history.html')


@app.route('/predict')
def project():
    return render_template('project.html')


@app.route('/predict', methods=['POST'])
def predict():

    if request.method == 'POST':
        # Get form values
        MedInc = float(request.form['MedInc'])
        HouseAge = float(request.form['HouseAge'])
        AveRooms = float(request.form['AveRooms'])
        AveBedrms = float(request.form['AveBedrms'])
        Population = float(request.form['Population'])
        AveOccup = float(request.form['AveOccup'])
        Latitude = float(request.form['Latitude'])
        Longitude = float(request.form['Longitude'])

        # Create input array
        features_dict = {
            'MedInc': 1,
            'HouseAge': 2,
            'AveRooms': 3,
            'AveBedrms': 4,
            'Population': 5,
            'AveOccup': 6,
            'Latitude': 7,
            'Longitude': 8
        }
        
        b_name=features_dict['MedInc']
        h_name=features_dict['HouseAge']
        a_name=features_dict['AveRooms']
        b_name=features_dict['AveBedrms']
        p_name=features_dict['Population']
        o_name=features_dict['AveOccup']
        l_name=features_dict['Latitude']
        MedInc=features_dict['MedInc']
        print("labels: ",MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude)
        labels=[[MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]]
        pred=model.predict(labels)
        # print(type(pred))
        # pred=np.ravel(pred)
        print("output: ",pred)
    return render_template('project.html', prediction=pred)

       

   
if __name__ == '__main__':
    app.run(debug=True)