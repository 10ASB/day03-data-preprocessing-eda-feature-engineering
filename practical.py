"""Run after prepare_demo.py. Requires pandas, numpy, matplotlib and scikit-learn."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('internB_delivery_delays.csv')
if not df.is_delayed.isin([0, 1]).all() or df.is_delayed.nunique() != 2:
    raise ValueError('Expected both binary classes and no missing targets')
df['order_value'] = pd.to_numeric(df.order_value.astype(str).str.replace(r'INR|,', '', regex=True), errors='coerce')
# Normalize first so INR 1,000 and 1000 do not cross the split as separate records.
before = len(df)
df = df.drop_duplicates()
print('Duplicate records removed after currency cleanup', before-len(df))
train, test = train_test_split(df, stratify=df.is_delayed, random_state=42, test_size=.2)
train, val = train_test_split(train, stratify=train.is_delayed, random_state=42, test_size=.25)
num = ['distance_km', 'order_value']
cat = ['product_category', 'warehouse_zone', 'payment_mode', 'courier_partner']
q1, q3 = train[num].quantile(.25), train[num].quantile(.75)
print('Missing', train.isna().sum(), 'IQR flags', ((train[num]<q1-1.5*(q3-q1)) | (train[num]>q3+1.5*(q3-q1))).sum())

def features():
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
        (make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore')), cat))

# Keep outcome fields away from the estimator, even if supplied in the CSV.
selected = num + cat
assert set(train.index).isdisjoint(val.index) and set(train.index).isdisjoint(test.index)
for label, source in [('valid', train), ('leaky demonstration', pd.concat([train, val]))]:
    prep = features().fit(source[selected])
    imputer, scaler = prep.transformers_[0][1].steps
    print(label, 'medians', imputer[1].statistics_, 'means', scaler[1].mean_)
    if label == 'valid':
        np.testing.assert_allclose(imputer[1].statistics_, train[num].median())
        np.testing.assert_allclose(scaler[1].mean_, train[num].fillna(train[num].median()).mean())
    clf = LogisticRegression().fit(prep.transform(train), train.is_delayed)
    print(label, 'validation accuracy', clf.score(prep.transform(val), val.is_delayed))
print('Including validation rows changes fitted statistics even when scores tie.')
model = make_pipeline(features(), LogisticRegression()).fit(train[selected], train.is_delayed)
assert set(model.classes_) == {0, 1}
print('Held-out accuracy', model.score(test[selected], test.is_delayed))
