"""Train the wine classifier and save it with joblib."""
import joblib
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

data = load_wine(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))

# Save feature order and slider ranges with the model so the app always matches training.
joblib.dump(
    {
        "model": model,
        "features": list(X.columns),
        "ranges": {c: (float(X[c].min()), float(X[c].max()), float(X[c].median())) for c in X},
        "classes": ["Cultivar 1", "Cultivar 2", "Cultivar 3"],
        "accuracy": float(accuracy),
    },
    "model.joblib",
)
print(f"Saved model.joblib (test accuracy {accuracy:.1%})")
