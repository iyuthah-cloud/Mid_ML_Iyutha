import mlflow
import mlflow.sklearn
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Load data
file_name = "Preprocessed_Balanced_dataset.csv"
df = pd.read_csv(file_name)

# Preprocessing (Simplified, adjust to match notebook)
X = df.drop(['Label', 'Attack_Category', 'Attack_sub_category'], axis=1)
X = pd.get_dummies(X, drop_first=True)
y = df['Label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Start MLflow run
with mlflow.start_run():
    # Define best parameters from notebook
    best_params = {
        'n_estimators': 100,
        'max_depth': None,
        'k': 10
    }
    
    # Create best pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', SelectKBest(score_func=f_classif, k=best_params['k'])),
        ('model', RandomForestClassifier(n_estimators=best_params['n_estimators'], 
                                        max_depth=best_params['max_depth'], 
                                        random_state=42))
    ])
    
    # Train
    pipeline.fit(X_train, y_train)
    
    # Predict
    y_pred = pipeline.predict(X_test)
    
    # Log metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    mlflow.log_params(best_params)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_macro", f1)
    
    # Log model
    mlflow.sklearn.log_model(pipeline, "model")
    
    print(f"Run completed. Accuracy: {acc}, F1: {f1}")
