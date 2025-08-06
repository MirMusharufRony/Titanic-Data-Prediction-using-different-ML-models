#%% Importing Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# %% Loading train data
train_data= pd.read_csv(r"C:\Users\musha\OneDrive\Desktop\Titanic Data Prediction using different ML models\titanic_train.csv")
train_data.head()
# %% Loading test data
test_data=pd.read_csv(r"C:\Users\musha\OneDrive\Desktop\Titanic Data Prediction using different ML models\titanic_test.csv")

# %% Checking null values
train_data.isnull().sum()
# %% Showing null values in a heatmap
sns.heatmap(train_data.isnull(),yticklabels=False,cbar=False,cmap='viridis')
# %% Countplot of the survived column
sns.countplot(x='Survived',data=train_data)
# %% Countplot of the survived column with sex column as hue
sns.countplot(x='Survived',hue='Sex',data=train_data,palette='RdBu_r')
# %% Countplot of the survived column with Pclass column as hue
sns.countplot(x='Survived',hue='Pclass',data=train_data)
# %% Distribution plot of the age column
sns.distplot(train_data['Age'].dropna(),kde=False,bins=30)
# %% Countplot of the SibSp column 
sns.countplot(x='SibSp',data=train_data)
# %% Distributiom of the fare column
sns.distplot(train_data['Fare'],kde=False,bins=40)
# %% Boxplot of the Pclass and Age column
sns.boxplot(x='Pclass',y='Age',data=train_data)
# %%
# There is a lot of missing data on the 'Age' column. A random forest model can be build to fill in the missing age data. 
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# %% Encoding categorical features
age_data = train_data.copy()
le = LabelEncoder()
age_data['Sex'] = le.fit_transform(age_data['Sex'])
if 'Embarked' in age_data.columns:
    age_data['Embarked'] = age_data['Embarked'].fillna(age_data['Embarked'].mode()[0])
    age_data['Embarked'] = le.fit_transform(age_data['Embarked'])
# %% Selecting features for age prediction
features = ['Pclass', 'Sex', 'SibSp', 'Parch', 'Fare']
if 'Embarked' in age_data.columns:
    features.append('Embarked')

# %% Splitting data into known and unknown ages
known_age = age_data[age_data['Age'].notnull()]
unknown_age = age_data[age_data['Age'].isnull()]

X_train = known_age[features]
y_train = known_age['Age']
X_test = unknown_age[features]
# %% Training a Random Forest Regressor
rfr = RandomForestRegressor(n_estimators=200, random_state=42)
rfr.fit(X_train, y_train)
# %% Predicting missing ages
predicted_ages = rfr.predict(X_test)
# %% Filling in the predicted ages
train_data.loc[train_data['Age'].isnull(), 'Age'] = predicted_ages
# %% Plotting the heatmap for missing data again
sns.heatmap(train_data.isnull(),yticklabels=False,cbar=False,cmap='viridis')
# Cabin column has too many missing data. The most common way of dealing with this type of column is to drop it.
# %% 
train_data.drop('Cabin', axis=1, inplace=True)
# %% Categorical feature conversion
Sex=pd.get_dummies(train_data['Sex'],drop_first=True)
Embarked=pd.get_dummies(train_data['Embarked'],drop_first=True)
train_data=pd.concat([train_data,Sex,Embarked], axis=1)

# %% Checking the head of the train data
train_data.head()
# %% 
train_data.columns
# %% Dropping the passengerid as they don't have any significant impact on the survival of a passenger
train_data.drop('PassengerId', axis=1, inplace=True)
# %% Dropping the name column for simplicity of the model
train_data.drop('Name', axis=1, inplace=True)
# %% Function to extract the prefix of a ticket 
def extract_ticket_prefix(ticket):
    parts = ticket.split()
    prefix = parts[0] if not parts[0].isdigit() else 'NONE'
    return prefix
# %% creating a column named TicketPrefix 
train_data['TicketPrefix'] = train_data['Ticket'].apply(extract_ticket_prefix)
# %% encoding the ticket prefix
from sklearn.preprocessing import LabelEncoder
le_prefix = LabelEncoder()
le_prefix.fit(train_data['TicketPrefix'])
# %% 
train_data['TicketPrefix'] = le_prefix.transform(train_data['TicketPrefix'])
# %%
print(train_data[['Ticket', 'TicketPrefix']].head())
# %% now the ticket column is not required anymore
train_data.drop('Ticket',axis=1,inplace=True)
# %%
train_data.columns
# %% 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
# %%
train_data.columns
# %% Dropping the sex and embarked column as they have already been converted into dummy variables
train_data.drop('Sex', axis=1, inplace=True)
train_data.drop('Embarked', axis=1, inplace=True)

# %% X and y value of the model
X1=train_data.drop('Survived', axis=1)
y1=train_data['Survived']
# %% splitting the data into train and test data for model performance analysis
X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.20, random_state=101)
# %% Scaling the data|
scaler= MinMaxScaler()
X1_train=scaler.fit_transform(X1_train)
X1_test=scaler.transform(X1_test)
# %%
X1_train
# %% Creating a Logistic Regression model first 
from sklearn.linear_model import LogisticRegression
logmodel= LogisticRegression()
# %% fitting the data into the model
logmodel.fit(X1_train,y1_train)
# %% predicted data
pred_log_model=logmodel.predict(X1_test)
# %% importing performance evaluation libraries
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
# %% Performance of the Logistic Regression Model
print("Accuracy:", accuracy_score(y1_test, pred_log_model))
print(confusion_matrix(y1_test, pred_log_model))
print(classification_report(y1_test, pred_log_model))

# %% Using KNN model
from sklearn.neighbors import KNeighborsClassifier

# %% Selecting the k the value for the knn model
error_rate=[]
for i in range(1,100):
    knn_model= KNeighborsClassifier(n_neighbors=i)
    knn_model.fit(X1_train, y1_train)
    pred_i= knn_model.predict(X1_test)
    error_rate.append(np.mean(pred_i != y1_test))
plt.plot(range(1,100), error_rate, color='blue', ls='--', marker='o', markerfacecolor='red')
plt.title('Error Rate vs k value')
plt.xlabel('K')
plt.ylabel('Error Rate')
# %% From the error rate vs k graph selecting k=18 so that the model does not overfit 
knn_model= KNeighborsClassifier(n_neighbors=18)
knn_model.fit(X1_train, y1_train)
# %% predicted values from the knn model
knn_pred= knn_model.predict(X1_test)
# %% Performance of the knn model
print("Accuracy:", accuracy_score(y1_test, knn_pred))
print(confusion_matrix(y1_test, knn_pred))
print(classification_report(y1_test, knn_pred))
# %% Prediction using Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
rfc_model=RandomForestClassifier(n_estimators=490)
rfc_model.fit(X1_train, y1_train)
rfc_model_pred= rfc_model.predict(X1_test)
# %% Performance of the Random Forest model
print("Accuracy:", accuracy_score(y1_test, rfc_model_pred))
print(confusion_matrix(y1_test, rfc_model_pred))
print(classification_report(y1_test, rfc_model_pred))
# %% Using SVM model
from sklearn.svm import SVC
svc_model= SVC(kernel='rbf', C=1.0, gamma='scale')
svc_model.fit(X1_train, y1_train)
svc_pred= svc_model.predict(X1_test)
# %% Performance of the svm model
print("Accuracy:", accuracy_score(y1_test, svc_pred))
print(confusion_matrix(y1_test, svc_pred))
print(classification_report(y1_test, svc_pred))
# %% Using Grid Search CV
from sklearn.model_selection import GridSearchCV
param_grid={'C':[0.1,1,10,100,1000], 'gamma':[1,0.1,0.01,0.001,0.0001]}
grid= GridSearchCV(SVC(), param_grid, verbose=3)
grid.fit(X1_train,y1_train)

grid_pred=grid.predict(X1_test)
# %% best estimators and parameters of the model
grid.best_params_
grid.best_estimator_
# %% Performance of the grid search cv model
print("Accuracy:", accuracy_score(y1_test, grid_pred))
print(confusion_matrix(y1_test, grid_pred))
print(classification_report(y1_test, grid_pred))
# %% Logistic Regression with L1 penalty
lasso = LogisticRegression(penalty='l1', solver='liblinear', C=1.0)
lasso.fit(X1_train, y1_train)
lasso_pred= lasso.predict(X1_test)

# %% Performance of the Lasso model
print("Accuracy:", accuracy_score(y1_test, lasso_pred))
print(confusion_matrix(y1_test, lasso_pred))
print(classification_report(y1_test, lasso_pred))
# %% Logistic Regression with L2 penalty
ridge_log = LogisticRegression(penalty='l2', solver='liblinear', C=1.0)
ridge_log.fit(X1_train, y1_train)
ridge_pred= ridge_log.predict(X1_test)
# %% Performance of the ridge classification model
print("Accuracy:", accuracy_score(y1_test, ridge_pred))
print(confusion_matrix(y1_test, ridge_pred))
print(classification_report(y1_test, ridge_pred))
# %% Using ANN model
X4= train_data.drop('Survived', axis=1).values
y4= train_data['Survived'].values
# %% Splitting the train and test data for ann model
X4_train, X4_test, y4_train, y4_test=train_test_split(X4, y4, test_size=0.2, random_state= 101)

# %% Scaling the data
X4_train= scaler.fit_transform(X4_train)
X4_test= scaler.transform(X4_test)

# %% Importing keras libraries
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# %% Checking the shape of the train data to select the input layer of the the neural network
X4_train.shape
# %%
print(np.bincount(y4_train))
# %% Building the model with callback function and dropout of 30% and 1 hidden layers
ann_model = Sequential()
ann_model.add(Dense(32, input_dim=X4_train.shape[1], activation='relu'))
ann_model.add(Dropout(0.3))
ann_model.add(Dense(16, activation='relu'))
ann_model.add(Dropout(0.3))
ann_model.add(Dense(1, activation='sigmoid'))

ann_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
ann_model.fit(x=X4_train, y=y4_train, epochs=600, validation_data=(X4_test, y4_test), batch_size=128)
# %% prediction from the ann model 
ann_pred= ann_model.predict(X4_test)
print(np.bincount(y4_train))
print(ann_pred.min(), ann_pred.max())
# %% plotting for selecting threshold
plt.hist(ann_pred, bins=50)
plt.title("ANN Prediction Probabilities")
plt.xlabel("Probability")
plt.ylabel("Frequency")
plt.show()

# %% Performance of the ann model with selecting threshold 0.35
ann_preds = (ann_pred > 0.35).astype(int).flatten()
print("Accuracy:", accuracy_score(y4_test, ann_preds))
print(confusion_matrix(y4_test, ann_preds))
print(classification_report(y4_test, ann_preds))
# %%
# Among them the best performing model is ann. So i will use the Ann model on my final test data.

# %% Working with test dataset
sns.heatmap(test_data.isnull(), yticklabels=False, cbar=False, cmap='viridis')

# %%
test_data.head()
# %%
test_data.drop('Name', axis=1, inplace=True)
Sex=pd.get_dummies(test_data['Sex'],drop_first=True)
Embarked=pd.get_dummies(test_data['Embarked'],drop_first=True)
test_data=pd.concat([test_data,Sex,Embarked], axis=1)
test_data['TicketPrefix'] = test_data['Ticket'].apply(extract_ticket_prefix)
le_prefix.fit(test_data['TicketPrefix'])
# %%
test_data['TicketPrefix'] = le_prefix.transform(test_data['TicketPrefix'])
print(test_data[['Ticket', 'TicketPrefix']].head())
age_data_test = test_data.copy()
age_data_test['Sex'] = le.fit_transform(age_data_test['Sex'])
if 'Embarked' in age_data_test.columns:
    age_data_test['Embarked'] = age_data_test['Embarked'].fillna(age_data_test['Embarked'].mode()[0])
    age_data_test['Embarked'] = le.fit_transform(age_data_test['Embarked'])
features = ['Pclass', 'Sex', 'SibSp', 'Parch', 'Fare']
if 'Embarked' in age_data_test.columns:
    features.append('Embarked')
known_age_test = age_data_test[age_data_test['Age'].notnull()]
unknown_age_test = age_data_test[age_data_test['Age'].isnull()]

X2_train = known_age_test[features]
y2_train = known_age_test['Age']
X2_test = unknown_age_test[features]
rfr = RandomForestRegressor(n_estimators=200, random_state=42)
rfr.fit(X2_train, y2_train)
predicted_ages_test = rfr.predict(X2_test)
test_data.loc[test_data['Age'].isnull(), 'Age'] = predicted_ages_test
# %%
sns.heatmap(test_data.isnull(), yticklabels=False, cbar=False, cmap='viridis')
# %%
test_data.drop('Cabin', axis=1, inplace=True)
# %%
test_data.drop('Ticket', axis=1, inplace=True)
# %%
test_data.isnull().sum()
# %%
test_data.drop('Sex', axis=1, inplace=True)
test_data.drop('Embarked', axis=1, inplace=True)
# %%
test_data['Fare'] = test_data['Fare'].fillna(test_data['Fare'].median())
# %%
test_data.isnull().sum()
# %%
X3_test= test_data.drop('PassengerId', axis=1)
# %%
X3_test= scaler.transform(X3_test)
# %%
test_predictions= ann_model.predict(X3_test)
# %%
test_predictions= (test_predictions > 0.35).astype(int).flatten()
# %%
submission = pd.DataFrame({
    'PassengerId': test_data['PassengerId'],
    'Survived': test_predictions
})
# %%
submission.to_csv('titanic_submission.csv', index=False)
print("Submission file saved as titanic_submission.csv")
# %%
