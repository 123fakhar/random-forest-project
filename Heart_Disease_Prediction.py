import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
data = pd.read_csv("heart.csv")
X = data.drop("target", axis = 1)
Y = data["target"]
X_train , X_test , Y_train , Y_test = train_test_split(X,Y, train_size=0.2, random_state=42,stratify=Y)
rf_model = RandomForestClassifier(n_estimators=200 , max_depth=6 , random_state=42)
rf_model.fit(X_train,Y_train)
y_predict = rf_model.predict(X_test)
print("Accuracy Score: ", accuracy_score(Y_test,y_predict))
print("Confusion Matrix: ", confusion_matrix(Y_test,y_predict))
print("Classification Report: ", classification_report(Y_test,y_predict))
feature_importance = pd.Series(rf_model.feature_importances_ , index= X.columns).sort_values(ascending = False)
print(feature_importance)

sns.countplot(x = "target", data = data)
plt.title("Target Distribution (Heart Diesease VS No Heart Disease)")
plt.xlabel("Heart Disease (1 = Yes, 0 = No)")
plt.ylabel("Count")
plt.show()
