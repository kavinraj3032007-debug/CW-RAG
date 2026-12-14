import os
from datetime import datetime
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)


def search_web(query):

    try:
        current_date = datetime.now().strftime("%B %d, %Y")

        # Detect live information queries
        live_keywords = [
            "current", "latest", "today",
            "now", "recent", "live",
            "news", "2026", "price",
            "weather", "who is"
        ]

        is_live = any(
            word in query.lower()
            for word in live_keywords
        )

        search_query = query

        if is_live:
            search_query += f" (updated information as of {current_date})"

        # Select search type
        topic = "news" if is_live else "general"

        response = client.search(
            query=search_query,
            topic=topic,
            search_depth="advanced",
            max_results=5,
            include_answer=False,
            time_range="month" if topic == "news" else None
        )

        results = []

        for item in response.get("results", []):

            results.append({
                "title": item.get("title", ""),
                "content": item.get("content", ""),
                "url": item.get("url", ""),
                "score": item.get("score", 0)
            })

        return results

    except Exception as e:

        print("Web Search Error:", e)

        return []