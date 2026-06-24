#Importing LinearRegression model from scikit-learn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,r2_score
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error 
import matplotlib.pyplot as plt
import seaborn as sns

#Simple dataset for demonstration
#'Salary' (Y) based on 'Years of Experience' (X)
np.random.seed(42)
years_of_experience =np.random.rand(100,1)*100 #Random values b/w 0 and 100
salary = 2 * years_of_experience + 10 + np.random.randn(100,1) * 20 #Linear Relation with noise data

#Dataframe for Visualization and Handling 
df_linear =pd.DataFrame({
    'Years_of_Experience' : years_of_experience.flatten(),
    'Salary':salary.flatten()
})

print("Sample Data Head:")
print(df_linear.head())

#Data Preparation 
#Features (X) and Target (Y)
X=df_linear[['Years_of_Experience']]
Y=df_linear['Salary']

#Split data into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

#Model Initialization and Training
model = LinearRegression()
model.fit(X_train,Y_train)

#Model Prediction
Y_pred = model.predict(X_test)

#Model Evaluation 
mse=mean_squared_error(Y_test,Y_pred)
r2=r2_score(Y_test,Y_pred)

print(f"\nModel Co-efficients (b1) : {model.coef_[0]:.2f}")
print(f"Model Intercept (b0): {model.intercept_:.2f}")
print(f"Mean Squared Error (MSE) : {mse:.2f}")

#Visualization of the Regression Line
plt.figure(figsize=(10,6))
sns.scatterplot(x='Years_of_Experience',y='Salary', data=df_linear, label='Actual Data')
plt.plot(X_test,Y_pred,color='blue',linewidth=2, label='Regression Line')
plt.title('Simple Linear Regression: Years of Experience vs. Salary')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.grid(True)
plt.show()