import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from pandas.core.common import random_state
from sklearn.linear_model import LinearRegression
df_sal = pd.read_csv('Salary_Data.csv')
df_sal.head()

x = df_sal.iloc[:, :1] 
y = df_sal.iloc[:, 1:]

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=0)

regression = LinearRegression()
regression.fit(xtrain, ytrain)

y_pred_test =  regression.predict(xtest) 
y_pred_test = regression.predict(xtrain)

plt.scatter(xtrain,ytrain, color = 'red')
plt.plot(xtrain, regression.predict(xtrain), color = 'blue')
plt.title('Training set')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()