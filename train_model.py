from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# تحميل بيانات Iris
iris = load_iris()
X = iris.data
y = iris.target

# تقسيم البيانات إلى تدريب واختبار
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# إنشاء وتدريب النموذج
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# حفظ الموديل في ملف
joblib.dump((model, iris.target_names), "model.pkl")

print("✅ Model trained and saved successfully!")
