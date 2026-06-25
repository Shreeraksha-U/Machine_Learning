#Importing PolynomialFeatures for creating polynomial terms
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score
import seaborn as sns


#Creating a synthetic non-linear dataset
np.random.seed(0)
X_poly = np.sort(np.random.rand(100,1)*10,axis=0)
y_poly = 2 * X_poly ** 2 - 5 * X_poly + 3 + np.random.randn(100,1) * 5

df_poly = pd.DataFrame({
    'Feature' : X_poly.flatten(),
    'Target' : y_poly.flatten()
})

print("Sample Non-Linear Data Head : ")
print(df_poly.head())
print(X_poly.size)

#Data Preparation
#Defining Features and Target
X = df_poly[['Feature']]
y = df_poly['Target']

#Splitting Data into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size= 0.2, random_state = 42)

#Transforming features to polynomial features
degree = 2 #Quadratic Polynomial (Degree 2)
poly_features = PolynomialFeatures(degree=degree)
X_train_poly = poly_features.fit_transform(X_train) #Transforming to get 1 column data
X_test_poly = poly_features.transform(X_test)

print(f"\nOriginal X_train shape: {X_train.shape}")
print(f"Transformed X_train_poly shape (with degree {degree}): {X_train_poly.shape}")
#No. of features increases = 1 (original) + 1 (intercept) + (degree-1) additional features
#For degree = 2, we get features [1,X, X^2]

#Model Initialization and Training
poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

#Model Prediction
y_pred_poly = poly_model.predict(X_test_poly)

#Model Evaluation 
mse_poly = mean_squared_error(y_test, y_pred_poly)
r2_poly = r2_score(y_test, y_pred_poly)

print(f"\nPolynomial Regression (Degree {degree}) Metrics:")
print(f"Mean Squared Error (MSE): {mse_poly:.2f}")
print(f"R-squared (R2): {r2_poly:.2f}")

#Visualization of Regression Curve
plt.figure(figsize=(10,6))
sns.scatterplot(x='Feature', y='Target', data=df_poly, label='Actual Data', alpha = 0.7)

#To plot Regression Line smoothly, we need to predict over a sorted range of X
X_plot = np.linspace(X.min(), X.max(), 100).reshape(-1,1)
X_plot_poly = poly_features.transform(X_plot)
y_plot_pred = poly_model.predict(X_plot_poly)

plt.plot(X_plot, y_plot_pred, color='red', linewidth = 2, label = f'Polynomial Regression (Degree {degree})')
plt.title(f'Polynomial Regression (Degree {degree})')
plt.xlabel('Feature')
plt.ylabel('Target')
plt.legend()
plt.grid()
plt.show()