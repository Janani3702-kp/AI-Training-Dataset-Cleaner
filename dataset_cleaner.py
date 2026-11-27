
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

# STEP 1: Create dataset

data = {
    "age": [20, 21, 22, 23, np.nan, 25, 22],
    "study_hours": [2, 4, 5, 6, 3, 8, 5],
    "attendance": [70, 80, 85, 90, 75, 95, 85],
    "result": [0, 1, 1, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

print("ORIGINAL DATASET")
print(df)


# STEP 2: Check dataset information

print("\nDATASET INFORMATION")
print(df.info())

print("\nMISSING VALUES")
print(df.isnull().sum())


# STEP 3: Remove duplicate rows

df = df.drop_duplicates()

print("\nAFTER REMOVING DUPLICATES")
print(df)


# STEP 4: Handle missing values

df["age"] = df["age"].fillna(df["age"].median())

print("\nAFTER HANDLING MISSING VALUES")
print(df)


# STEP 5: Separate input and output

X = df.drop("result", axis=1)

y = df["result"]


# STEP 6: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# STEP 7: Display training and testing data

print("\nTRAINING DATA")
print(X_train)

print("\nTESTING DATA")
print(X_test)

print("\nTRAINING SIZE:", len(X_train))
print("TESTING SIZE:", len(X_test))


# STEP 8: Save cleaned dataset

df.to_csv("cleaned_dataset.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")
