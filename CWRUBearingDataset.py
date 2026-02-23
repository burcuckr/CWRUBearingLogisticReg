import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
#from sklearn.impute import SimpleImputer
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
df = pd.read_csv("ML/feature_time_48k_2048_load_1.csv")
print(df.head())

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state= 19)

#imputer = SimpleImputer(missing_values=np.nan , strategy= 'mean')
#imputer.fit(X_train)

#X_train = imputer.transform(X_train)
#X_test = imputer.transform(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=2000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

cm = confusion_matrix(y_test,y_pred )
plt.figure() #temiz bir grafik sayfası açmak için
plt.imshow(cm) #confusion matrixi resim gibi gösterir.
plt.xlabel = "real values"
plt.ylabel = "predictions"
plt.title = "Confusion Matrix" #hangi sınıflandırma kısmında kaç tane hata yaptı görmek için kullanılır. diagonal dışında kalan kısımlar hata kısımlarıdır!


classes = np.unique(y_test) #datasetindeki class isimleri
#eksenlere sınıf isimlerini yazdırma.
plt.xticks(range(len(classes)), classes, rotation = 90)
plt.yticks(range(len(classes)), classes)

plt.colorbar()
plt.tight_layout() #grafiği düzenler
plt.show() #grafikte diagonalin koyu renk olması iyi model olduğunu gösterir.

print(accuracy_score(y_test, y_pred))
print("machine predictions: ",y_pred)
print("Real values: ",y_test)

