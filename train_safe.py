# train_safe.py
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

print("Loading data...")
df = pd.read_csv(r"C:\Users\POOJA O\OneDrive\Desktop\takeitsmart\HR-Employee-Attrition (1).csv", encoding='latin-1')
X = df.drop(columns=['Attrition'])
y = (df['Attrition'] == 'Yes').astype(int)

num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

print("Preprocessing...")
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
])

pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training model...")
pipeline.fit(X_train, y_train)

print(f"Train accuracy: {pipeline.score(X_train, y_train):.4f}")
print(f"Test accuracy: {pipeline.score(X_test, y_test):.4f}")

with open("attrition_pipeline_safe.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("Model saved as attrition_pipeline_safe.pkl")