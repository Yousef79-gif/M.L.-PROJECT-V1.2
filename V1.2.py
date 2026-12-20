import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score 

ba = pd.read_csv('Student_Classification_Dataset_500.csv')


print(ba.head())

ba 

ba.info()

x = ba.drop("class" , axis=1)
y = ba["class"]

x_train , x_test , y_train , y_test = train_test_split(x , y ,test_size=0.2 , random_state= 45)

model_LR = LogisticRegression()
model_LR(x.train, y_train)
y_pred = model_LR.predict(x_test)
accuracy = accuracy_score(y_test , y_pred)

print("Model Accuracy: " , accuracy)