import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error,r2_score,accuracy_score

df = pd.read_csv("heart.csv")
print(df.isna().sum())

df = df[["age", "sex", "cp", "trestbps", "chol", "thalach", "exang", "oldpeak", "ca","target"]]
print(df.head(10))
print(df.columns)

X = df.drop("target",axis=1)
y = df["target"]
X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)

model = LogisticRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("ACTUAL TARGET  : ",list(y_test))
print("MODEL PREDICT  : ",y_pred)
print("MAE  : ",round(mean_absolute_error(y_test,y_pred),2))
print("r2",round(r2_score(y_test,y_pred),2))
print(accuracy_score(y_test,y_pred))