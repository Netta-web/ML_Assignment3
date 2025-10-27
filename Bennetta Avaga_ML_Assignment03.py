# Import Libraries 
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt

# Load Dataset
df  = pd.read_csv("C:\\Users\\user\\Downloads\\Lab3\\customer__data.csv")
df.head()

# Preprocess Data
encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Split features and target
X = df.drop('Buy Product (Target)', axis=1).values
y = df['Buy Product (Target)'].values

# Feature scaling for faster convergence
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Add bias (intercept) column
X = np.c_[np.ones((X.shape[0], 1)), X]  
y = y.reshape(-1, 1)



def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def compute_cost(X, y, theta):
    m = len(y)
    h = sigmoid(X.dot(theta))
    epsilon = 1e-8
    cost = (-1/m) * (y.T.dot(np.log(h + epsilon)) + (1 - y).T.dot(np.log(1 - h + epsilon)))
    return cost.item()

def gradient_descent(X, y, theta, alpha, iterations):
    m = len(y)
    cost_history = []
    
    for i in range(iterations):
        h = sigmoid(X.dot(theta))
        gradient = (1/m) * X.T.dot(h - y)
        theta -= alpha * gradient
        cost_history.append(compute_cost(X, y, theta))
    
    return theta, cost_history

def predict(X, theta, threshold=0.5):
    probs = sigmoid(X.dot(theta))
    return (probs >= threshold).astype(int)


# Train Model
theta = np.zeros((X.shape[1], 1))
alpha = 0.01
iterations = 1000

theta, cost_history = gradient_descent(X, y, theta, alpha, iterations)

# Evaluate Model
predictions = predict(X, theta)
accuracy = np.mean(predictions == y)
print(f"Accuracy: {accuracy:.4f}")

# Plot Cost Function
plt.plot(range(iterations), cost_history, 'b-')
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Cost Function Convergence")
plt.show()

# Interactive Prediction
feature_cols = df.drop('Buy Product (Target)', axis=1).columns

def interactive_prediction():
    new_data = []
    
    for col in feature_cols:   # use the same set of features
        val = input(f"Enter {col}: ")
        
        if col in encoders:  # categorical → encode
            if val in encoders[col].classes_:
                val = encoders[col].transform([val])[0]
            else:
                print(f"⚠️ '{val}' not seen in training data for {col}. Defaulting to 0.")
                val = 0
        else:  # numeric
            try:
                val = float(val)
            except ValueError:
                print(f"⚠️ Invalid input for {col}. Defaulting to 0.")
                val = 0
                
        new_data.append(val)

    # Ensure same number of features as training
    new_data = np.array(new_data).reshape(1, -1)

    # Apply scaling + bias
    new_data = scaler.transform(new_data)
    new_data = np.c_[np.ones((1, 1)), new_data]
    
    prob = sigmoid(new_data.dot(theta))
    print(f"Predicted probability: {prob[0][0]:.4f}")
    if prob < 0.4:
        result = "Unlikely to Buy"
    elif prob < 0.6:
        result = "Might Buy (Uncertain)"
    else:
        result = "Likely to Buy"

    print(f"Prediction: {result}")
    
interactive_prediction()