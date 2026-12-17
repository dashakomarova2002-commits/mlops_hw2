import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1. Строим графики для EDA (по сырым данным)
print("Строим корреляцию и выбросы...")
df_raw = pd.read_csv('data/raw/train.csv')

# Корреляционная матрица
num_cols = df_raw.select_dtypes(include=['float64', 'int64']).columns
plt.figure(figsize=(10, 8))
sns.heatmap(df_raw[num_cols].corr(), annot=False, cmap='coolwarm')
plt.title('Корреляционная матрица')
plt.tight_layout()
plt.savefig('correlation.png', dpi=300)
plt.close()

# Boxplot (выбросы)
plt.figure(figsize=(8, 4))
sns.boxplot(x=df_raw['Departure Delay in Minutes'])
plt.title('Выбросы в задержке вылета')
plt.tight_layout()
plt.savefig('boxplot.png', dpi=300)
plt.close()

# 2. Строим матрицу ошибок
print("Строим матрицу ошибок...")
# Загружаем уже сохраненную модель (обучать заново НЕ нужно)
artifact = joblib.load('models/airline_model.pkl')
model = artifact['model']

# Загружаем обработанный тест
test_df = pd.read_csv('data/processed/test.csv')
X_test = test_df.drop(columns=['satisfaction'])
y_test = test_df['satisfaction'].astype(int)

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

# Рисуем матрицу
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues')
plt.title('Матрица ошибок')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

print("Готово! Все графики сохранены в папку с проектом.")