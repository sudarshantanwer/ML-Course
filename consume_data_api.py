import ast
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('datasets/social_media_data.csv')

df['city'] = df['address'].apply(lambda x: ast.literal_eval(x)['city'])
city_counts = df['city'].value_counts().head(10)
plt.figure(figsize=(10, 6))
plt.pie(city_counts, labels=city_counts.index, autopct='%1.1f%%', startangle=140)
plt.title('Top 10 Cities in Social Media Data')
plt.show()