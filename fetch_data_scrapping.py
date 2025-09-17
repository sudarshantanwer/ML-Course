import requests
from bs4 import BeautifulSoup 
import pandas as pd
from urllib import robotparser

rp = robotparser.RobotFileParser() 
rp.set_url("http://books.toscrape.com/robots.txt") 
rp.read() 

if not rp.can_fetch("*", "/catalogue/"):
    print("❌ Scraping not allowed")
else:
    print("✅ Scraping allowed")
    books_data = [] 

    for page in range(1, 6): 
        response = requests.get(f"http://books.toscrape.com/catalogue/page-{page}.html") 
        soup = BeautifulSoup(response.text, "html.parser") 
        print(soup.prettify())  

        for book in soup.find_all("article", class_="product_pod"):
            books_data.append({
                "title": book.h3.a["title"],
                "price": float(book.find("p", class_="price_color").text[2:]),
                "rating": book.p["class"][1]
            })
    df = pd.DataFrame(books_data) 
    df.to_csv("datasets/books_dataset.csv", index=False)
    print(df.head())


