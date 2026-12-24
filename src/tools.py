import time
import requests
from langchain_core.tools import tool

WIKI_URL = "https://en.wikipedia.org/w/api.php"

@tool
def search_wikipedia(query: str) -> dict:
    """Search Wikipedia and return the title, link and text of the best matching page."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 1, # only the best result
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": 1, # plain text instead of html
    }
    try:
        # sometimes wikipedia answers "search is too busy", so we try up to 4 times
        for attempt in range(4):
            # wikipedia blocks requests that have no User-Agent
            response = requests.get(WIKI_URL, params=params, headers={"User-Agent": "langgraph-lab/1.0"}, timeout=20)
            response.raise_for_status()
            data = response.json()
            if "error" not in data:
                break
            time.sleep(3)
        if "error" in data:
            return {"error": data["error"]["info"]}

        pages = data.get("query", {}).get("pages", {})
        if not pages:
            return {"error": f"No page found for '{query}'"}
        page = list(pages.values())[0]
        # the full page is too long for a small model so we only take the first part
        return {"title": page["title"], "url": page["fullurl"], "text": page["extract"][:4000]}
    except Exception as e:
        return {"error": str(e)}
