import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn import metrics 
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm

dataframe= pd.read_csv("D:\\parkinson_classification\\parkinson.csv")

# print(dataframe.head())
# print(dataframe.tail())
# print(dataframe.describe())
# print(dataframe.shape)
# print(dataframe.isnull().sum())
# print(dataframe.isnull().sum().sum())

x= dataframe.drop(["name", "status"], axis= 1)

# print(x)
# print(y)

for i in range(len(dataframe)):
    if(dataframe.loc[i, "status"]>=0.5):
        dataframe.loc[i, "status"]= 1
    else:
        dataframe.loc[i, "status"]= 0

y= dataframe["status"]
# print(y)

x_train, x_test, y_train, y_test= train_test_split(x, y, test_size=0.1, random_state=2)

# scaler= StandardScaler()
# x_scaled= scaler.fit_transform(x_train)
# x_test_scaled= scaler.transform(x_test)

# print(x_scaled)

model= svm.SVC()
model.fit(x_train, y_train)

train_data= model.predict(x_train)
print(metrics.accuracy_score(y_train, train_data))

test_data= model.predict(x_test)
print(metrics.accuracy_score(y_test, test_data))
