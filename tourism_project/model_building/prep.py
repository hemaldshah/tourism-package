
#import neccesary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
# for converting text data in to numerical representation
from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_csv("tourism_project/data/tourism.csv")

#identify if any columns in the dataset df have null values
df.isnull().sum()

# Identify in the data is there are any duplicates
df.duplicated().sum()

#For all categorical columns pring the unqique categorical values
categorical_columns = df.select_dtypes(include=['object']).columns
for column in categorical_columns:
    unique_values = df[column].unique()
    print(f"Unique values in column '{column}':")
    print(unique_values)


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


#compute the count of each of the unique values for the categorical column
categorical_columns = df.select_dtypes(include=['object']).columns
for column in categorical_columns:
    value_counts = df[column].value_counts()
    print(f"Value counts for column '{column}':")
    print(value_counts)

# check for unique values for all the numeric columns except Unamned and CustomerId
numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns
numeric_columns = numeric_columns.drop(['Unnamed: 0', 'CustomerID'])
for column in numeric_columns:
    unique_values = df[column].unique()
    print(f"Unique values in column '{column}':")
    print(unique_values)

# Drop unique identifier column (not useful for modeling) unnamed, customerid
df = df.drop(['Unnamed: 0', 'CustomerID'], axis=1)

# define target variable Product Taken
target_variable = 'ProdTaken'

# Split the data into features (X) and the target variable (y)
X = df.drop(target_variable, axis=1)
y = df[target_variable]

# perform encoding for categorical columns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


binary_cols = ['TypeofContact', 'Gender']
nominal_cols = ['Occupation', 'MaritalStatus']
ordinal_cols = ['Designation', 'ProductPitched']

ordinal_categories = [
    ['Executive', 'Manager', 'Senior Manager', 'AVP', 'VP'],          # Designation
    ['Basic', 'Standard', 'Deluxe', 'Super Deluxe', 'King']           # ProductPitched
]

preprocessor = ColumnTransformer(
    transformers=[
        ('binary', OneHotEncoder(drop='if_binary', handle_unknown='ignore'), binary_cols),
        ('nominal', OneHotEncoder(handle_unknown='ignore', sparse_output=False), nominal_cols),
        ('ordinal', OrdinalEncoder(categories=ordinal_categories), ordinal_cols),
    ],
    remainder='passthrough'
)

transformed_data = preprocessor.fit_transform(X)
X_encoded = pd.DataFrame(
    transformed_data,
    columns=preprocessor.get_feature_names_out(),
    index=df.index
)

#view the head rows of endcoded dataset
X_encoded.head()

# Perform train-test split
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
