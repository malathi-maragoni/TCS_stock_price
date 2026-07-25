import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Title
st.title("🚢 Titanic Survivor Prediction Project")

# Load dataset
df = sns.load_dataset("titanic")

# Encode categorical features with LabelEncoder
label_enc = LabelEncoder()
for col in ["sex", "class", "embarked", "alive"]:
    df[col] = label_enc.fit_transform(df[col].astype(str))

# Drop rows with missing values in critical columns
df = df.dropna(subset=["age", "fare", "sex", "class", "embarked", "alive"])

X = df[["sex", "age", "class", "fare", "embarked"]]
y = df["alive"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset Overview", "📈 Exploratory Analysis", "🤖 Model Results", "🔍 Custom Prediction"])

with tab1:
    st.subheader("Dataset Preview")
    st.write(df.head())
    st.write("Shape:", df.shape)

with tab2:
    st.subheader("Feature Correlation Heatmap")
    corr = df[["sex", "age", "class", "fare", "embarked", "alive"]].corr()
    fig, ax = plt.subplots()
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("Survival by Sex")
    fig, ax = plt.subplots()
    sns.countplot(x="sex", hue="alive", data=df, ax=ax)
    st.pyplot(fig)

with tab3:
    st.sidebar.header("Model Settings")
    model_choice = st.sidebar.selectbox("Choose Model", ["Decision Tree", "Random Forest", "Logistic Regression"])

    if model_choice == "Decision Tree":
        max_depth = st.sidebar.slider("Max Depth", 1, 10, 3)
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    elif model_choice == "Random Forest":
        n_estimators = st.sidebar.slider("Number of Trees", 10, 200, 100)
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    else:
        model = LogisticRegression(max_iter=200)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    st.subheader("Model Performance")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.text("Classification Report:\n" + classification_report(y_test, y_pred))

    if model_choice in ["Decision Tree", "Random Forest"]:
        st.subheader("Feature Importance")
        importances = model.feature_importances_
        feat_df = pd.DataFrame({"Feature": X.columns, "Importance": importances}).sort_values(by="Importance", ascending=False)
        st.write(feat_df)

        fig, ax = plt.subplots()
        sns.barplot(x="Importance", y="Feature", data=feat_df, ax=ax)
        st.pyplot(fig)

    if model_choice == "Decision Tree":
        st.subheader("Decision Tree Visualization")
        fig, ax = plt.subplots(figsize=(12, 6))
        plot_tree(model, feature_names=X.columns, class_names=["Not Survived", "Survived"], filled=True)
        st.pyplot(fig)

with tab4:
    st.subheader("Custom Passenger Prediction")

    sex = st.selectbox("Sex", ["male", "female"])
    age = st.slider("Age", 1, 80, 30)
    pclass = st.selectbox("Class", ["First", "Second", "Third"])
    fare = st.slider("Fare", 0, 500, 50)
    embarked = st.selectbox("Embarked", ["C", "Q", "S"])

    sex_val = 0 if sex == "male" else 1
    class_val = {"First": 1, "Second": 2, "Third": 3}[pclass]
    embarked_val = {"C": 0, "Q": 1, "S": 2}[embarked]

    input_data = pd.DataFrame([[sex_val, age, class_val, fare, embarked_val]],
                              columns=["sex", "age", "class", "fare", "embarked"])

    prediction = model.predict(input_data)[0]
    st.write("Prediction:", "✅ Survived" if prediction == 1 else "❌ Did Not Survive")
