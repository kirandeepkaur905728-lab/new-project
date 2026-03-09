from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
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

        company = request.form['company']
        typename = request.form['typename']
        ram = int(request.form['ram'])
        weight = float(request.form['weight'])
        touchscreen = int(request.form['touchscreen'])
        ips = int(request.form['ips'])
        screen_size = float(request.form['screen_size'])
        resolution = request.form['resolution']
        cpu = request.form['cpu']
        hdd = int(request.form['hdd'])
        ssd = int(request.form['ssd'])
        gpu = request.form['gpu']
        os = request.form['os']


        # Example encoding dictionaries (must match training notebook)

        company_dict = {
            'Dell':0, 'HP':1, 'Lenovo':2, 'Asus':3,
            'Apple':4, 'Acer':5, 'MSI':6
        }

        typename_dict = {
            'Notebook':0,
            'Gaming':1,
            'Ultrabook':2,
            '2 in 1 Convertible':3,
            'Workstation':4
        }

        os_dict = {
            'Windows':0,
            'Mac':1,
            'Linux':2,
            'No OS':3
        }

        company = company_dict[company]
        typename = typename_dict[typename]
        os = os_dict[os]


        print("Input Data:", company, typename, ram, weight, touchscreen,
              ips, screen_size, resolution, cpu, hdd, ssd, gpu, os)


        labels = [[company, typename, ram, weight, touchscreen,
                   ips, screen_size, hdd, ssd, os]]

        pred = model.predict(labels)

        print("Predicted Price:", pred)


        return render_template('project.html', prediction=round(pred[0],2))

    return render_template('project.html')


if __name__ == '__main__':
    app.run(debug=True)