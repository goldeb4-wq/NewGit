print("hello, world!2")

# ניתוח מלא של נתוני הטיטאניק

# הקרנת קבצים נדרשת
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# קריאת קובץ הנתונים
# אם הקובץ אינו זמין, יש להוריד אותו מהקישור הרשמי של kaggle: https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv
df = pd.read_csv('titanic.csv')

print("סקירת נתונים:")
print(df.head())
print("\nמידע כללי:")
print(df.info())
print("\nנתונים חסרים בכל עמודה:")
print(df.isnull().sum())

print("\nסטטיסטיקות תיאוריות:")
print(df.describe(include='all'))

# פילוח הישרדות
survived_count = df['Survived'].value_counts()
print("\nפילוח ניצולים:")
print(survived_count)

# הצגת אחוזי הישרדות
print("\nאחוז הניצולים מתוך כלל הנוסעים: {:.2f}%".format(df['Survived'].mean()*100))

# פילוח מגדר הישרדות
print("\nפילוח הישרדות לפי מגדר:")
print(df.groupby('Sex')['Survived'].mean())

# פילוח הישרדות לפי מחלקה
print("\nפילוח הישרדות לפי מחלקה:")
print(df.groupby('Pclass')['Survived'].mean())

# פילוח הישרדות לפי גיל ממוצע
print("\nגיל ממוצע של ניצולים לעומת לא ניצולים:")
print(df.groupby('Survived')['Age'].mean())

# השפעת גיל על הישרדות - חלוקה לגילאים
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], labels=['ילד','נער','צעיר','מבוגר','קשיש'])
print("\nפילוח הישרדות לפי קבוצות גיל:")
print(df.groupby('AgeGroup')['Survived'].mean())

# קורלציות עיקריות
print("\nקורלציות בין משתנים:")
print(df.corr(numeric_only=True))

# ויזואליזציות עיקריות

# 1. התפלגות הישרדות
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Distribution")
plt.xticks([0,1], ['Did not survive', 'Survived'])
plt.show()

# 2. הישרדות לפי מגדר
plt.figure(figsize=(6,4))
sns.barplot(x='Sex', y='Survived', data=df)
plt.title("Survival Rate by Sex")
plt.show()

# 3. הישרדות לפי מחלקה
plt.figure(figsize=(6,4))
sns.barplot(x='Pclass', y='Survived', data=df)
plt.title("Survival Rate by Class")
plt.show()

# 4. התפלגות גיל לניצולים/לא ניצולים
plt.figure(figsize=(8,4))
sns.histplot(df[df['Survived']==1]['Age'].dropna(), bins=20, color='g', label='Survived', kde=True)
sns.histplot(df[df['Survived']==0]['Age'].dropna(), bins=20, color='r', label='Not Survived', kde=True)
plt.legend()
plt.title("Age Distribution by Survival")
plt.show()