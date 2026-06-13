import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'PassengerId' in df.columns:
        df.drop('PassengerId', axis=1, inplace=True)
    if 'Name' in df.columns:
        df.drop('Name', axis=1, inplace=True)
    if 'Ticket' in df.columns:
        df.drop('Ticket', axis=1, inplace=True)
    if 'Cabin' in df.columns:
        df.drop('Cabin', axis=1, inplace=True)

    df['FamilySize'] = df.get('SibSp', 0) + df.get('Parch', 0) + 1

    if 'Age' in df.columns:
        df['Age'] = df['Age'].fillna(df['Age'].median())
    if 'Fare' in df.columns:
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    if 'Embarked' in df.columns:
        if df['Embarked'].isnull().any():
            df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode().iat[0])

    if 'Sex' in df.columns:
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

    if 'Embarked' in df.columns:
        df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked')

    return df
