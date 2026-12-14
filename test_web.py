from web_search import search_web

query = "Who is the current Chief Minister of Tamil Nadu?"

results = search_web(query)

for result in results:

    print("\nTitle:", result["title"])

    print("Content:", result["content"])

    print("URL:", result["url"])