import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import OrdinalEncoder

# 1. Create the classic 14-day Play Tennis dataset
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool', 'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
    'PlayTennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}

df = pd.DataFrame(data)

# 2. Separate features (X) and target variable (y)
X = df.drop(columns=['PlayTennis'])
y = df['PlayTennis']

# 3. Encode categorical variables to numerical values
# Using OrdinalEncoder keeps tracking of category categories clean
encoder = OrdinalEncoder()
X_encoded = pd.DataFrame(encoder.fit_transform(X), columns=X.columns)

# 4. Initialize and fit the Decision Tree Classifier
# Using entropy criterion mirrors the traditional ID3 calculation method
clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
clf.fit(X_encoded, y) #Train the model

# 5. Predict on a new sample: [Outlook='Sunny', Temperature='Mild', Humidity='Normal', Wind='Weak']
new_sample = pd.DataFrame([['Sunny', 'Mild', 'Normal', 'Weak']], columns=X.columns)
new_sample_encoded = encoder.transform(new_sample)
prediction = clf.predict(new_sample_encoded)

print(f"Prediction for the new sample: {prediction[0]}")

# 6. Plot the resulting Decision Tree
plt.figure(figsize=(12, 8))
plot_tree(clf,
          feature_names=X.columns,
          class_names=clf.classes_,
          filled=True,
          rounded=True)
plt.show()

