import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# load dataset
df =pd.read_csv('Dataset .csv')
# data preprocessing
df['Cuisines'] = df['Cuisines'].fillna('UNKNOWN')
# Cleaning
df['Has Table booking'] = df['Has Table booking'].map({'Yes': 1, 'No': 0})
df['Has Online delivery'] = df['Has Online delivery'].map({'Yes': 1, 'No': 0})
# selection
features = ['Average Cost for two', 'Has Table booking', 'Has Online delivery', 'Price range', 'Votes']
target = 'Aggregate rating'
X = df[features]
y = df[target]
# splitting to train&test
X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# step1-train
model = LinearRegression()
model.fit(X_train, Y_train)
# predict after training/learning
Y_pred = model.predict(X_test)
# final accuracy
mse = mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)
print("\n" + "="*30)
print("Task  1 results are as follows: ")
print("="*30)
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared Score (R2):    {r2:.4f}")
print("="*30)
# data visualization
plt.figure(figsize=(16, 10))
sns.regplot(x=Y_test, y=Y_pred, scatter_kws={'alpha':0.3}, line_kws={'color':'blue'})
plt.title('Actual vs. Predicted Restaurant Ratings')
plt.xlabel('Actual Rating')
plt.ylabel('Predicted Rating')
plt.savefig('task1_analysis.png')
print("\n Results are printed and 'task1_analysis.png' has been saved.")
plt.show()