import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# -------------------------
# Load and prepare the data
# -------------------------
df = pd.read_csv("Iris.csv")

le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

X = df.iloc[:, 1:-1]
y = df.iloc[:, -1]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=0
)

# Model
knn = KNeighborsClassifier()
knn.fit(X_train, y_train)

# -------------------------
# Streamlit UI
# -------------------------
st.title("Iris Flower Prediction")

sepal_length = st.number_input("SepalLengthCm:", value=0.0)
sepal_width = st.number_input("SepalWidthCm:", value=0.0)
petal_length = st.number_input("PetalLengthCm:", value=0.0)
petal_width = st.number_input("PetalWidthCm:", value=0.0)

if st.button("Predict"):
    
    input_data=[[sepal_length,sepal_width,petal_length,petal_width]]

    input_scaled=scaler.transform(input_data)

    input_predict=knn.predict(input_scaled)

    transform_pred=le.inverse_transform(input_predict)[0]

    st.success(f"predicted flower is {transform_pred}")
