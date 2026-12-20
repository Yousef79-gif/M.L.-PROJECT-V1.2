#Step 1: Load and Explore the dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score 

scd = pd.read_csv('Student_Classification_Dataset_500.csv')
print(scd.head())
scd.info()

#Step 2: Separate x (Features) and y (label)
x = scd.drop("class" , axis=1)
y = scd["class"]

#step 3: split the data into training and testing sets 
x_train , x_test , y_train , y_test = train_test_split(x , y ,test_size=0.2 , random_state= 45)

#step 4: train the model
model_LR = LogisticRegression()
model_LR.fit(x.train, y_train)

#Step 5: predict labels for x_test 
y_pred = model_LR.predict(x_test)

#Step 6: compare the prediction with y_test to evaluate the model 
accuracy = accuracy_score(y_test , y_pred)
print("Model Accuracy: " , accuracy)