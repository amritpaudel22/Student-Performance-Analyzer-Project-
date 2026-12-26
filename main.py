import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib.pyplot as plt

data=pd.read_csv("Students Performance Dataset.csv")

#input and output declearation
X=data[['Study_Hours_per_Week','Attendance (%)','Midterm_Score','Assignments_Avg','Quizzes_Avg','Projects_Score','Stress_Level (1-10)','Sleep_Hours_per_Night']]
y=data['Final_Score']
from sklearn.model_selection import train_test_split
model=LinearRegression()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

predicted_score = model.predict(X_test)



# model.fit(X,y)
# predicted_score=model.predict(X)

mae=mean_absolute_error(y_test,predicted_score)
mse=mean_squared_error(y_test,predicted_score)
rmse=np.sqrt(mse)
r2=r2_score(y_test,predicted_score)

print("Mean Absolute Error (MAE):", round(mae,2))
print("Mean Squared Error (MSE):", round(mse,2))
print("Root Mean Squared Error (RMSE):", round(rmse,2))
print("R2 Score(model accuracy):", round(r2,4))

#histogram
# plt.figure(figsize=(10,6))
# plt.hist(data['Study_Hours_per_Week'],bins=30,color='red',edgecolor='black')
# plt.title('Final Score Distribution')
# plt.xlabel("Distribution of Scores")
# plt.ylabel('no.of students')
# plt.grid(True)
# plt.show()

#scatterd plot 
# plt.figure(figsize=(10,6))
# plt.scatter(X,y,color='blue',label='Scatter plot of Final score')
# plt.title('Model Prediction vs Actual score')
# plt.xlabel(" Study Hours Per week")
# plt.ylabel('actual scores')
# plt.grid(True)
# plt.show()

new_hour=[15,85,80,75,80,77,5,7.9]
pred=model.predict([new_hour])

print(' For someone who studies 15 hours predicted marks:',pred[0])

print(X.shape)
print(y.shape)
print(data.isnull().sum())
print(data.describe())


