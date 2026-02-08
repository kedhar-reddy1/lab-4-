import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score
from sklearn.metrics import mean_squared_error,r2_score


data=pd.read_csv("dataset.csv")


#A1
X=np.random.randint(1,11,size=(20,2))
y=np.array([0 if i[0]+i[1]<11 else 1 for i in X])

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3)

model=KNeighborsClassifier(n_neighbors=3)
model.fit(X_train,y_train)

train_pred=model.predict(X_train)
test_pred=model.predict(X_test)

train_cm=confusion_matrix(y_train,train_pred)
test_cm=confusion_matrix(y_test,test_pred)

train_precision=precision_score(y_train,train_pred)
train_recall=recall_score(y_train,train_pred)
train_f1=f1_score(y_train,train_pred)

test_precision=precision_score(y_test,test_pred)
test_recall=recall_score(y_test,test_pred)
test_f1=f1_score(y_test,test_pred)

print("Training Confusion Matrix")
print(train_cm)
print(train_precision,train_recall,train_f1)

print("Test Confusion Matrix")
print(test_cm)
print(test_precision,test_recall,test_f1)


#A2
y_actual=np.array([120,150,170,200,220])
y_predicted=np.array([130,145,160,210,215])

mse=mean_squared_error(y_actual,y_predicted)
rmse=np.sqrt(mse)
mape=np.mean(np.abs((y_actual-y_predicted)/y_actual))*100
r2=r2_score(y_actual,y_predicted)

print(mse,rmse,mape,r2)


#A3
for cls,color in zip([0,1],['blue','red']):
    idx=y==cls
    plt.scatter(X[idx,0],X[idx,1],c=color)
plt.xlabel("X")
plt.ylabel("Y")
plt.show()


#A4
x=np.arange(0,10.1,0.1)
y_grid=np.arange(0,10.1,0.1)
xx,yy=np.meshgrid(x,y_grid)
grid=np.c_[xx.ravel(),yy.ravel()]

knn=KNeighborsClassifier(n_neighbors=3)
knn.fit(X,y)
grid_pred=knn.predict(grid)

plt.scatter(grid[:,0],grid[:,1],c=grid_pred,cmap='bwr',alpha=0.3)
plt.scatter(X[:,0],X[:,1],c=y,cmap='bwr',edgecolors='k')
plt.xlabel("X")
plt.ylabel("Y")
plt.show()


#A5
for k in [1,5,7]:
    knn=KNeighborsClassifier(n_neighbors=k)
    knn.fit(X,y)
    grid_pred=knn.predict(grid)

    plt.scatter(grid[:,0],grid[:,1],c=grid_pred,cmap='bwr',alpha=0.3)
    plt.scatter(X[:,0],X[:,1],c=y,cmap='bwr',edgecolors='k')
    plt.title("k="+str(k))
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()


#A7
params={'n_neighbors':list(range(1,15))}
knn=KNeighborsClassifier()
grid_search=GridSearchCV(knn,params,cv=5)
grid_search.fit(X,y)

print(grid_search.best_params_)
print(grid_search.best_score_)
