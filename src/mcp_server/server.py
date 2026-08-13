"""FastMCP server exposing the Connoisseur Companion restaurant corpus.

Serves one resource and three tools over the Model Context Protocol:

    Resource  culinary-map://california   Human-readable digest of the corpus
    Tool      get_restaurant_info         Lookup by (partial) name
    Tool      recommend_by_vibe           Free-text vibe search + filters
    Tool      get_review                  Review lookup, joined via itemId

Run directly to start the server on stdio:

    python src/mcp_server/server.py
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

mcp = FastMCP("Connoisseur-Server")

# Data lives at <repo>/data; this file is at <repo>/src/mcp_server/.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RESTAURANT_DATA_PATH = DATA_DIR / "structured_restaurant_data.json"
REVIEW_DATA_PATH = DATA_DIR / "augmented_user_review.json"

MAX_TEXT_EXCERPTS = 5

# Words carrying no discriminating signal in a vibe query.
STOPWORDS = frozenset(
    """a an and are as at be but by for from have in is it me of on or somewhere
    something the to want with place places restaurant restaurants spot spots
    looking like good best near""".split()
)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_restaurants() -> list[dict[str, Any]]:
    """Structured restaurant records produced in Module 1."""
    with open(RESTAURANT_DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_reviews() -> list[dict[str, Any]]:
    """Augmented user reviews produced in Module 1."""
    with open(REVIEW_DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def restaurants_by_item_id() -> dict[int, dict[str, Any]]:
    """Index restaurants by itemId — the join key used by the review data."""
    return {r["itemId"]: r for r in load_restaurants() if r.get("itemId") is not None}


def _text(value: Any) -> str:
    """Lowercase a possibly-null field. `vibe` is null for at least one record."""
    return value.lower() if isinstance(value, str) else ""


def _searchable(restaurant: dict[str, Any]) -> str:
    """Concatenate the descriptive fields a vibe query should match against."""
    parts = [
        restaurant.get("vibe"),
        restaurant.get("environment"),
        restaurant.get("type"),
        restaurant.get("food_style"),
        restaurant.get("location"),
        *(restaurant.get("signatures") or []),
    ]
    return " ".join(_text(p) for p in parts)


def _tokenize(query: str) -> list[str]:
    """Split a query into meaningful search terms."""
    cleaned = "".join(c if c.isalnum() or c.isspace() else " " for c in query.lower())
    return [t for t in cleaned.split() if len(t) > 2 and t not in STOPWORDS]


def _summary(restaurant: dict[str, Any]) -> dict[str, Any]:
    """Compact projection used in list responses.

    itemId is included because 29 restaurant names are non-unique in the
    corpus — some are genuinely distinct venues sharing a name, others are
    near-duplicate extractions. itemId is the only reliable identifier.
    """
    return {
        "itemId": restaurant["itemId"],
        "name": restaurant["name"],
        "location": restaurant["location"],
        "food_style": restaurant["food_style"],
        "type": restaurant["type"],
        "rating": restaurant["rating"],
        "price_range": restaurant["price_range"],
        "vibe": restaurant.get("vibe"),
        "signatures": restaurant.get("signatures", []),
    }


# --------------------------------------------------------------------------
# Resource
# --------------------------------------------------------------------------

@mcp.resource("culinary-map://california")
def get_culinary_map() -> str:
    """The California culinary map: every restaurant in the corpus rendered as
    readable prose, including location, style, rating, price band, vibe,
    setting, and signature dishes."""
    lines: list[str] = [
        "CALIFORNIA CULINARY MAP",
        f"{len(load_restaurants())} restaurants",
        "",
    ]
    for r in load_restaurants():
        price = "$" * int(r["price_range"]) if r.get("price_range") else "n/a"
        lines.append(f"## {r['name']} — {r['location']}")
        lines.append(
            f"{r['type']} · {r['food_style']} · rated {r['rating']} · {price}"
        )
        if r.get("vibe"):
            lines.append(f"Vibe: {r['vibe']}")
        lines.append(f"Setting: {r['environment']}")
        if r.get("signatures"):
            lines.append("Signatures: " + ", ".join(r["signatures"]))
        if r.get("shortcomings"):
            lines.append("Shortcomings: " + ", ".join(r["shortcomings"]))
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

@mcp.tool()
def get_restaurant_info(restaurant_name: str) -> str:
    """Look up a restaurant by name and return its full structured record —
    location, food style, rating, price range, vibe, setting, signature
    dishes, and known shortcomings. Matching is partial and case-insensitive,
    so "gilded" finds "The Gilded Artichoke"."""
    query = restaurant_name.lower().strip()
    if not query:
        return json.dumps(
            {"status": "invalid_input", "message": "restaurant_name is required."},
            indent=2,
        )

    matches = [r for r in load_restaurants() if query in r["name"].lower()]

    if not matches:
        # Offer near misses on any word of the query to keep the agent moving.
        tokens = [t for t in query.split() if len(t) > 2]
        near = [
            r["name"]
            for r in load_restaurants()
            if any(t in _searchable(r) or t in r["name"].lower() for t in tokens)
        ][:5]
        return json.dumps(
            {
                "status": "not_found",
                "message": f"No restaurant matching '{restaurant_name}'.",
                "did_you_mean": near,
            },
            indent=2,
        )

    return json.dumps(
        {"status": "found", "count": len(matches), "results": matches},
        indent=2,
    )


@mcp.tool()
def recommend_by_vibe(
    vibe: str,
    max_price: int | None = None,
    min_rating: float | None = None,
    limit: int = 10,
) -> str:
    """Find restaurants matching an atmosphere, cuisine, or neighbourhood
    keyword — for example "bohemian", "romantic", "Silver Lake", or "seafood".
    Searches vibe tags, setting descriptions, type, food style, location, and
    signature dishes.

    Optionally filter by max_price (1-4, where 4 is most expensive) and
    min_rating (0-5). Multi-word queries match on any term, and results are
    ranked by how many terms they hit, then by rating.
    """
    terms = _tokenize(vibe)
    if not terms:
        return json.dumps(
            {
                "status": "invalid_input",
                "message": "Provide at least one descriptive word to search on.",
            },
            indent=2,
        )

    scored: list[tuple[int, float, dict[str, Any], str]] = []

    for r in load_restaurants():
        if max_price is not None and r["price_range"] > max_price:
            continue
        if min_rating is not None and r["rating"] < min_rating:
            continue

        haystack = _searchable(r) + " " + r["name"].lower()
        hits = sum(1 for t in terms if t in haystack)
        if hits:
            excerpt = f"{r['name']} ({r['location']}): {r['environment']}"
            scored.append((hits, r["rating"], _summary(r), excerpt))

    # Most query terms matched first, then highest rated.
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)

    results = [
        {**summary, "terms_matched": hits} for hits, _, summary, _ in scored[:limit]
    ]
    excerpts = [row[3] for row in scored[:MAX_TEXT_EXCERPTS]]

    return json.dumps(
        {
            "status": "found" if scored else "no_matches",
            "vibe_searched": vibe,
            "terms_used": terms,
            "filters": {"max_price": max_price, "min_rating": min_rating},
            "count": len(scored),
            "results": results,
            "descriptive_excerpts": excerpts,
        },
        indent=2,
    )


@mcp.tool()
def get_review(restaurant_name: str) -> str:
    """Retrieve the user review for a restaurant, including the reviewer's
    rating, review text, and AI-generated captions describing the photos they
    posted. Reviews are joined to restaurants on itemId. Only a subset of
    restaurants in the corpus has a review."""
    query = restaurant_name.lower().strip()
    index = restaurants_by_item_id()

    matching_review = None
    matched_restaurant = None
    for review in load_reviews():
        restaurant = index.get(review.get("itemId"))
        if restaurant and query and query in restaurant["name"].lower():
            matching_review = review
            matched_restaurant = restaurant
            break

    if not matching_review:
        reviewed = [
            index[rv["itemId"]]["name"]
            for rv in load_reviews()
            if rv.get("itemId") in index
        ]
        return json.dumps(
            {
                "status": "not_found",
                "message": f"No review on file for '{restaurant_name}'.",
                "restaurants_with_reviews": reviewed,
            },
            indent=2,
        )

    return json.dumps(
        {
            "status": "found",
            "restaurant": matched_restaurant["name"],
            "location": matched_restaurant["location"],
            "reviewer": matching_review.get("userId"),
            "rating": matching_review.get("rating"),
            "title": matching_review.get("title"),
            "review_text": matching_review.get("text"),
            "visit_date": matching_review.get("date"),
            "image_captions": matching_review.get("image_captions", []),
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run()
