import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error 

data= pd.read_csv("D:/Solar_Power_Project/solar_plant_with_synthetic_features.csv")



print("\n FIRST 5 ROWS")
print(data.head())

print("\nDATASET SHAPE")
print(data.shape)

print("\nCOLUMNS")
print(data.columns)

data=data.dropna()

x=data[
[
    'AMBIENT_TEMPERATURE',
    'MODULE_TEMPERATURE',
    'IRRADIATION',
    'HUMIDITY',
    'HEIGHT',
    'PANEL_ANGLE'
]    
]
y=data['AC_POWER']

print("\n INPUT FEATURES")
print(x.head())
print("OUTPUT VARIABLES")
print(y.head())

x_train , x_test , y_train , y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:",x_train.shape)
print("Testing Data Shape:",x_test.shape)

model=LinearRegression()

model.fit(
    x_train,
    y_train
)
print("Model Trained Successfully")
joblib.dump(model,"solar_power_model.pkl")
print("Model saved successfully as solar_power_model.pkl")
features_names=x.columns.tolist()
joblib.dump(features_names,"features_names.pkl")
pred= model.predict(x_test)
print("First 10 Predictons")
for i in range(10):
    print(pred[i])

score=r2_score(
    y_test,
    pred
)
print("R2 score=",score)

mae=mean_absolute_error(
    y_test,
    pred
)
print("Mean Absolute Error=",mae)

plt.figure(figsize=(8,6))
plt.scatter(
    y_test,
    pred
)
plt.xlabel("Actual AC Power")
plt.ylabel("Predicted AC Power")
plt.title("Solar Power Prediction using Linear Regression")
plt.savefig("D:/Solar_Power_Project/prediction_graph2.png")
print("Graph savedd successfully")

print("Intercept=")
print(model.intercept_)
print("Coefficients=")
for feature,coef in zip(x.columns,model.coef_):
    print(feature,":",coef)


ambient_temp=float(
    input("Enter Ambient Temperature:")
)
module_temp=float(
    input("Enter Module Temperature:")
)
irradiance=float(
    input("Enter Irradiation:")
)
humidity=float(
    input("Enter Humidity:")
)
height=float(
    input("Enter Height:")
)
angle=float(
    input("Enter Panel Angle:")
)
new_data=pd.DataFrame(
    [[
    ambient_temp,
    module_temp,
    irradiance,
    humidity,
    height,
    angle
   ]],
   columns=[
       'AMBIENT_TEMPERATURE',
       'MODULE_TEMPERATURE',
       'IRRADIATION',
       'HUMIDITY',
       'HEIGHT',
       'PANEL_ANGLE'
   ]
)
new_prediction=model.predict(new_data)
print("Predicted AC Power=")
print(new_prediction[0])
