"""python telco.py path/to/Telco-Customer-Churn.csv. Install pandas matplotlib scikit-learn.
Obtain the IBM Telco CSV locally. No customer rows are written to the report.
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df = pd.read_csv(sys.argv[1]).drop_duplicates('customerID')
df['TotalCharges'] = pd.to_numeric(df.TotalCharges,errors='coerce')
df['Churn'] = df.Churn.map({'Yes':1,'No':0})
assert df.Churn.notna().all()
a,b = train_test_split(df,stratify=df.Churn,random_state=42)
fig,axes = plt.subplots(2,3,figsize=(15,9))
lines = ['# Churn patterns in training data','These associations do not establish causality.']
for ax,field in zip(axes.flat,['Contract','InternetService','TechSupport','Partner','PaperlessBilling','SeniorCitizen']):
    rates = 100*a.groupby(field).Churn.mean().sort_values()
    rates.plot.bar(ax=ax,rot=20,color='teal',ylabel='Churn (%)')
    lines.append(f'- {field} had highest churn for {rates.idxmax()} ({rates.max():.1f}%) and lowest for {rates.idxmin()} ({rates.min():.1f}%).')
fig.tight_layout()
fig.savefig('churn.png')
fig,axes = plt.subplots(1,2,figsize=(10,4))
a.tenure.hist(ax=axes[0])
axes[0].set(xlabel='Tenure in months',ylabel='Customers')
cols = ['tenure','MonthlyCharges','TotalCharges']
matrix = a[cols+['Churn']].corr()
axes[1].imshow(matrix,vmin=-1,vmax=1,cmap='coolwarm')
axes[1].set_xticks(range(4),matrix.columns,rotation=30)
axes[1].set_yticks(range(4),matrix.columns)
fig.tight_layout()
fig.savefig('correlations.png')
cats = ['Contract','InternetService','TechSupport','Partner','PaperlessBilling']
prep = make_column_transformer((make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),cols),
                               (OneHotEncoder(handle_unknown='ignore'),cats))
model = make_pipeline(prep,LogisticRegression(max_iter=500)).fit(a,a.Churn)
score = roc_auc_score(b.Churn,model.predict_proba(b)[:,1])
lines.append(f'Held-out ROC AUC was {score:.3f}.')
with open('telco_summary.md','w',encoding='utf8') as file:
    file.write('\n\n'.join(lines))
print(*lines,sep='\n')
