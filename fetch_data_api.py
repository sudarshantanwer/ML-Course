import pandas as pd  
import requests
import os

posts = requests.get("https://jsonplaceholder.typicode.com/posts")
users = requests.get("https://jsonplaceholder.typicode.com/users")

posts_df = pd.DataFrame(posts.json())
users_df = pd.DataFrame(users.json())

merged_df = posts_df.merge(users_df, left_on='userId', right_on='id')


os.makedirs('datasets', exist_ok=True)

merged_df.to_csv('datasets/social_media_data.csv', index=False)





