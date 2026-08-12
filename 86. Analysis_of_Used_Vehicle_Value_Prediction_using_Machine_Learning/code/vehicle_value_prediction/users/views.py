from ast import alias
from concurrent.futures import process
from django.shortcuts import render

# Create your views here.
from django.shortcuts import render, HttpResponse
from django.contrib import messages


from .forms import UserRegistrationForm
from .models import UserRegistrationModel
from django.conf import settings
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
import datetime as dt
from sklearn import preprocessing, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn.metrics import classification_report


# Create your views here.

def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            print('Data is Valid')
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
            print("Invalid form")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})

def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(
                loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})



def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})

def DatasetView(request):
    path = settings.MEDIA_ROOT + "//" + 'used_cars.csv'
    df = pd.read_csv(path)
    df = df.to_html
    return render(request, 'users/viewdataset.html', {'data': df})
#######################################################################################
import pandas as pd
import numpy as np
import re
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from django.shortcuts import render
from django.conf import settings
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib
matplotlib.use('Agg')  # Use the non-interactive Agg backend


# Global variables for model and preprocessor
model = None
preprocessor = None

# Preprocessing helper functions
def preprocess_mileage(mileage_str):
    """Converts mileage string to a numeric value, safely handling None values."""
    if mileage_str is None:
        return np.nan  # Return NaN for missing values
    mileage_str = mileage_str.replace(',', '').replace(' mi.', '')
    try:
        return float(mileage_str)
    except ValueError:
        return np.nan  # If conversion fails, return NaN

def extract_engine_size(engine_str):
    """Extract engine size from string safely."""
    if engine_str is None:
        return np.nan  # Handle NoneType engine strings
    match = re.search(r'(\d+(\.\d+)?)L', engine_str)
    return float(match.group(1)) if match else np.nan

# Training view for price prediction
def training(request):
    # Load the dataset
    data_path = os.path.join(settings.MEDIA_ROOT, 'used_cars.csv')
    df = pd.read_csv(data_path)

    # Step 1: Data Preprocessing
    df['milage'] = df['milage'].apply(preprocess_mileage)
    df['engine_size'] = df['engine'].apply(extract_engine_size)

    # Clean price column
    df['price'] = df['price'].str.replace(',', '').str.replace('$', '', regex=False)
    df['price'] = pd.to_numeric(df['price'], errors='coerce')

    # Remove outliers based on IQR
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df['price'] >= (Q1 - 1.5 * IQR)) & (df['price'] <= (Q3 + 1.5 * IQR))]

    # Define features and target
    X = df[['brand', 'model', 'model_year', 'milage', 'fuel_type', 'engine_size', 'transmission', 'ext_col', 'int_col', 'accident', 'clean_title']]
    y = df['price']

    # Step 2: Create and save the model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    numeric_features = ['model_year', 'milage', 'engine_size']
    categorical_features = ['brand', 'model', 'fuel_type', 'transmission', 'ext_col', 'int_col', 'accident', 'clean_title']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('regressor', LinearRegression())])

    model.fit(X_train, y_train)

    # Save the model and preprocessor
    joblib.dump(model, 'model.pkl')
    joblib.dump(preprocessor, 'preprocessor.pkl')

    # Step 3: Evaluate model performance
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    cv_scores = cross_val_score(model, X, y, cv=5)

    # Plot 1: Actual vs Predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.7)
    plt.title('Actual vs Predicted Prices')
    plt.xlabel('Actual Prices')
    plt.ylabel('Predicted Prices')
    plt.grid(True)
    plt.savefig(os.path.join(settings.MEDIA_ROOT, 'actual_vs_predicted.png'))
    plt.close()

    # Plot 2: Residuals plot
    residuals = y_test - y_pred
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True)
    plt.title('Distribution of Residuals')
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig(os.path.join(settings.MEDIA_ROOT, 'residuals_distribution.png'))
    plt.close()

    # Plot 3: Residuals vs Predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.7)
    plt.title('Residuals vs Predicted Prices')
    plt.xlabel('Predicted Prices')
    plt.ylabel('Residuals')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.grid(True)
    plt.savefig(os.path.join(settings.MEDIA_ROOT, 'residuals_vs_predicted.png'))
    plt.close()

    context = {
        'train_score': train_score,
        'test_score': test_score,
        'cv_scores': cv_scores,
        'mean_cv_score': cv_scores.mean(),
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'actual_vs_predicted_plot': 'actual_vs_predicted.png',
        'residuals_distribution_plot': 'residuals_distribution.png',
        'residuals_vs_predicted_plot': 'residuals_vs_predicted.png',
        'MEDIA_URL': settings.MEDIA_URL, 
    }

    return render(request, 'users/training.html', context)

# Prediction view for price prediction
def prediction(request):
    global model, preprocessor

    # Load the model and preprocessor if not already loaded
    if model is None or preprocessor is None:
        if os.path.exists('model.pkl') and os.path.exists('preprocessor.pkl'):
            model = joblib.load('model.pkl')
            preprocessor = joblib.load('preprocessor.pkl')
        else:
            return render(request, 'users/predictForm.html', {'error': 'Model has not been trained yet.'})

    if request.method == 'POST':
        # Collect user input
        user_input = {
            'brand': request.POST.get('brand'),
            'model': request.POST.get('model'),
            'model_year': request.POST.get('model_year'),
            'milage': preprocess_mileage(request.POST.get('milage')),
            'fuel_type': request.POST.get('fuel_type'),
            'engine_size': extract_engine_size(request.POST.get('engine')),
            'transmission': request.POST.get('transmission'),
            'ext_col': request.POST.get('ext_col'),
            'int_col': request.POST.get('int_col'),
            'accident': request.POST.get('accident'),
            'clean_title': request.POST.get('clean_title')
        }

        # Convert the input to a DataFrame
        input_df = pd.DataFrame([user_input])

        # Predict the price using the trained model
        predicted_price = model.predict(input_df)[0]
        
        # Ensure no negative prices
        predicted_price = max(predicted_price, 0)

        return render(request, 'users/predictForm.html', {
            'user_input': user_input,
            'predicted_price': predicted_price
        })

    return render(request, 'users/predictForm.html')

