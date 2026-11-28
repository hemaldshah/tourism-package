
#import neccesary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
# for converting text data in to numerical representation
from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_csv("tourism_project/data/tourism.csv")


# correct the categorical value Female
df['Gender'] = df['Gender'].replace('Fe Male', 'Female')

#post the update validate the unique categorical values for Gender
unique_values = df['Gender'].unique()
print(unique_values)

# merge the category value unmarried in MaritalStatus to Single
df['MaritalStatus'] = df['MaritalStatus'].replace('Unmarried', 'Single')

#post the update validate the unique categorical values for MaritalStatus
unique_values = df['MaritalStatus'].unique()
print(unique_values)

# Drop unique identifier column (not useful for modeling) unnamed, customerid
df = df.drop(['Unnamed: 0', 'CustomerID'], axis=1)

# define target variable Product Taken
target_variable = 'ProdTaken'

# Split the data into features (X) and the target variable (y)
X = df.drop(target_variable, axis=1)
y = df[target_variable]

# Perform train-test split
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
