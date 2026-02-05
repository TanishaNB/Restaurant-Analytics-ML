import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# loading the given dataset
df = pd.read_csv("Dataset .csv")
# Cleaning
df.drop_duplicates(inplace=True)
df['Restaurant Name'] = df['Restaurant Name'].fillna('')
df['Cuisines'] = df['Cuisines'].fillna('Unknown')
df['City'] = df['City'].fillna('Unknown')
# cleaning based on addresses
if 'Address' in df.columns:
    df['Address'] = df['Address'].fillna('')
else:
    df['Address'] = df['City'] 
# target hunting and extraction
df['Primary_Cuisine'] = df['Cuisines'].apply(lambda x: x.split(',')[0])
top_10 = df['Primary_Cuisine'].value_counts().nlargest(10).index
df = df[df['Primary_Cuisine'].isin(top_10)].copy()
# encode the target
le = LabelEncoder()
y = le.fit_transform(df['Primary_Cuisine'])
# encoding cusine based on city
le_city = LabelEncoder()
df['City_Code'] = le_city.fit_transform(df['City'])
# transform cost
df['Norm_Cost'] = np.log1p(df['Average Cost for two'])
# normcost rating votes code
numerical_cols = ['Norm_Cost', 'Aggregate rating', 'Votes', 'City_Code']
scaler = StandardScaler()
X_num = scaler.fit_transform(df[numerical_cols])
df['Text_Feature'] = df['Restaurant Name'] + " " + df['Address']
word_tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words='english')
X_word = word_tfidf.fit_transform(df['Text_Feature'])
char_tfidf = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=3000)
X_char = char_tfidf.fit_transform(df['Restaurant Name'])
# combining all the features
X = hstack([X_num, X_word, X_char])
# splitting data to train 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
#svm used
svm = LinearSVC(class_weight='balanced', max_iter=5000, dual='auto')
# Calibrate SVC to get predict_proba support
clf_svm = CalibratedClassifierCV(svm) 
#random Forest
rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
#ensemble
voting_clf = VotingClassifier(
    estimators=[('svm', clf_svm), ('rf', rf)],
    voting='soft'  
)
print("Training Ensemble Model...")
voting_clf.fit(X_train, y_train)
#final accuracy
y_pred = voting_clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("=" * 40)
print(f"NEW ACCURACY: {accuracy * 100:.2f}%")
print("=" * 40)
print(classification_report(le.inverse_transform(y_test), le.inverse_transform(y_pred)))
#data visualization
plt.figure(figsize=(12, 10))
cm = confusion_matrix(le.inverse_transform(y_test), le.inverse_transform(y_pred), labels=top_10)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=top_10, yticklabels=top_10)
plt.title("Ensemble Model Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=45)
plt.show()