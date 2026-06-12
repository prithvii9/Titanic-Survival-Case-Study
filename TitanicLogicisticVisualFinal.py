import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure,show
import seaborn as sns
from seaborn import countplot
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

def MarvellousTatanicLogistic(Datapath):
    line = '-'*100
    df = pd.read_csv(Datapath)

    print(line)
    print("Dataset Loaded Succesfully: ")
    print(df.head())
    
    print(line)
    print("Dimention of Dataset is :",df.shape)
    print(line)

    df.drop(columns=['Passengerid', 'zero'], inplace=True)
    print(line)
    print("Dimention of Dataset is :",df.shape)
    print(line)

    #Filled Missing Values
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace = True)
    
    figure()
    target = "Survived"
    countplot(data = df, x= target).set_title("Survived vs Non Survived")
    #show()

    figure()
    target = "Survived"
    countplot(data = df,x= target, hue = 'Sex').set_title("Based on gender")
    #show()
    
    figure()
    target = "Survived"
    countplot(data = df,x= target, hue = 'Pclass').set_title("Based on Pasanger Class")
    #show()

    figure()
    df['Age'].plot.hist().set_title("Age Report")
    #show()

    figure()
    df['Fare'].plot.hist().set_title("Fare Report")
    #show()

    plt.figure(figsize=(10,6))
    sns.heatmap(df.corr(), annot= True, cmap='coolwarm')
    plt.title("Feature Corellation Heatmap")
    #plt.show()

    x = df.drop(columns = ['Survived'] )
    y = df['Survived']

    print("Dimension of Target :",x.shape)
    print("Dimension of Labels: ",y.shape)

    scaler = StandardScaler()
    x_scale = scaler.fit_transform(x)

    x_train, x_test , y_train , y_test = train_test_split(x_scale,y,test_size=0.2, random_state=42)

    model = LogisticRegression()
    model.fit(x_train,y_train)

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test,y_pred)
    cm = confusion_matrix(y_test,y_pred)

    print("Accuracy is : ",accuracy)
    print("Confusion Matrix: ")
    print(cm)
    

def main():

    MarvellousTatanicLogistic("MarvellousTitanicDataset.csv")


if __name__ == "__main__":
    main()