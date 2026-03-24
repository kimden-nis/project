# ============================================================
# generate_data.py  —  Creates sample goodreads_data.csv and
#                      prerelease_data.csv in the data/ folder.
# Run once: python generate_data.py
# ============================================================

import os
import random
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)
os.makedirs("data", exist_ok=True)

# ── shared pools ─────────────────────────────────────────────

GENRES = [
    "Fiction", "Fantasy", "Mystery", "Thriller", "Romance",
    "Science Fiction", "Horror", "Historical Fiction", "Biography",
    "Self-Help", "Young Adult", "Children", "Literary Fiction",
    "Crime", "Adventure", "Philosophy", "Psychology", "Business",
    "Health", "Travel",
]

AUTHORS = [
    "James Patterson", "Stephen King", "Nora Roberts", "John Grisham",
    "Danielle Steel", "Dean Koontz", "Clive Cussler", "Tom Clancy",
    "Patricia Cornwell", "Lee Child", "Harlan Coben", "Karin Slaughter",
    "Lisa Gardner", "Tess Gerritsen", "Michael Connelly", "Janet Evanovich",
    "Sandra Brown", "David Baldacci", "Jeffery Deaver", "Stuart Woods",
    "Robin Cook", "Ken Follett", "Nelson DeMille", "Vince Flynn",
    "Brad Thor", "Daniel Silva", "Steve Berry", "Joseph Finder",
    "Lisa Scottoline", "Fern Michaels", "Debbie Macomber", "Mary Higgins Clark",
    "Sue Grafton", "Sara Paretsky", "Nevada Barr", "Margaret Maron",
    "Laura Lippman", "Laurie R. King", "Elizabeth George", "P.D. James",
]

PUBLISHERS = [
    "Penguin Random House", "HarperCollins", "Simon & Schuster",
    "Hachette Book Group", "Macmillan Publishers", "Scholastic",
    "Bloomsbury", "Oxford University Press", "Wiley", "Pearson",
]

TITLE_WORDS = [
    "The", "A", "Dark", "Lost", "Hidden", "Secret", "Last", "First",
    "Silent", "Broken", "Shadow", "Light", "Fire", "Storm", "Night",
    "Day", "Blood", "Iron", "Glass", "Steel", "Cold", "Burning",
    "Forgotten", "Fallen", "Rising", "Edge", "Heart", "Mind", "Soul",
    "Kingdom", "Empire", "World", "City", "House", "Room", "Door",
    "Road", "Path", "Journey", "War", "Peace", "Love", "Death", "Life",
    "Time", "Dream", "Fear", "Hope", "Truth", "Lie", "Game", "Code",
]

DESC_TEMPLATES = [
    "A gripping tale of {theme} that will keep you on the edge of your seat. When {char} discovers a {secret}, everything changes.",
    "In a world torn apart by {conflict}, one {char} must find the courage to {action}. A powerful story of {theme} and redemption.",
    "The bestselling author returns with a thrilling story of {theme}. {char} has always known that {secret}, but nothing could prepare them for what comes next.",
    "A sweeping epic that spans generations, exploring the depths of {theme}. Perfect for fans of {genre} fiction.",
    "When {char} uncovers a long-buried {secret}, they are drawn into a dangerous world of {conflict}. A masterful blend of {theme} and suspense.",
    "An unforgettable journey through {theme} and self-discovery. {char} must confront {conflict} before it is too late.",
    "From the acclaimed author comes a bold new story about {theme}, {conflict}, and the search for truth. {char} will stop at nothing.",
    "A dazzling exploration of {theme} set against the backdrop of {setting}. Critics are calling it the book of the year.",
]

THEMES    = ["love", "betrayal", "survival", "identity", "justice", "power", "loss", "redemption"]
CHARS     = ["a young detective", "an unlikely hero", "a brilliant scientist", "a grieving mother",
             "a former soldier", "a determined journalist", "a reclusive artist", "a struggling teacher"]
SECRETS   = ["dark conspiracy", "hidden past", "buried truth", "dangerous secret", "shocking revelation"]
CONFLICTS = ["corruption", "war", "betrayal", "injustice", "a deadly threat", "a hidden enemy"]
ACTIONS   = ["fight back", "uncover the truth", "save the ones they love", "expose the lies"]
SETTINGS  = ["Victorian London", "modern New York", "a remote island", "the deep South", "Tokyo", "Paris"]


def random_description(genre):
    tmpl = random.choice(DESC_TEMPLATES)
    return tmpl.format(
        theme=random.choice(THEMES),
        char=random.choice(CHARS),
        secret=random.choice(SECRETS),
        conflict=random.choice(CONFLICTS),
        action=random.choice(ACTIONS),
        genre=genre,
        setting=random.choice(SETTINGS),
    )


def random_genres():
    n = random.randint(1, 3)
    return random.sample(GENRES, n)


def random_title():
    n = random.randint(2, 5)
    return " ".join(random.choices(TITLE_WORDS, k=n))


# ── 1. WARM DATA (goodreads_data.csv) ────────────────────────
# 1 000 books with rating history

print("🔹 Generating goodreads_data.csv …")

warm_rows = []
for i in range(1000):
    genre_list  = random_genres()
    is_popular  = random.random() < 0.30   # ~30% popular

    # popular books have more ratings
    if is_popular:
        num_ratings = random.randint(50_000, 2_000_000)
        avg_rating  = round(random.uniform(3.8, 5.0), 2)
    else:
        num_ratings = random.randint(100, 49_999)
        avg_rating  = round(random.uniform(2.5, 4.2), 2)

    pub_year = random.randint(1990, 2024)

    warm_rows.append({
        "Book"             : random_title(),
        "Author"           : random.choice(AUTHORS),
        "Avg_Rating"       : avg_rating,
        "Num_Ratings"      : f"{num_ratings:,}",
        "Genres"           : str(genre_list),
        "Description"      : random_description(genre_list[0]),
        "Publisher"        : random.choice(PUBLISHERS),
        "Publication_Year" : pub_year,
    })

warm_df = pd.DataFrame(warm_rows)
warm_df.to_csv("data/goodreads_data.csv", index=False)
print(f"  ✅ Saved data/goodreads_data.csv  ({len(warm_df)} rows)")


# ── 2. COLD DATA (prerelease_data.csv) ───────────────────────
# 400 pre-release books — no rating history, but has marketing signals

print("🔹 Generating prerelease_data.csv …")

cold_rows = []
for i in range(400):
    genre_list  = random_genres()
    is_popular  = random.random() < 0.30

    # popular books have stronger pre-release signals
    if is_popular:
        author_pop       = round(random.uniform(0.6, 1.0), 3)
        genre_trend      = round(random.uniform(0.5, 1.0), 3)
        preorder         = random.randint(5_000, 100_000)
        social_mentions  = random.randint(10_000, 500_000)
        early_reviews    = random.randint(50, 500)
        marketing_spend  = round(random.uniform(50_000, 500_000), 2)
    else:
        author_pop       = round(random.uniform(0.0, 0.6), 3)
        genre_trend      = round(random.uniform(0.0, 0.5), 3)
        preorder         = random.randint(0, 4_999)
        social_mentions  = random.randint(0, 9_999)
        early_reviews    = random.randint(0, 49)
        marketing_spend  = round(random.uniform(0, 49_999), 2)

    cold_rows.append({
        "Book"                   : random_title(),
        "Author"                 : random.choice(AUTHORS),
        "Genres"                 : str(genre_list),
        "Description"            : random_description(genre_list[0]),
        "author_popularity"      : author_pop,
        "genre_trend_score"      : genre_trend,
        "preorder_volume"        : preorder,
        "social_media_mentions"  : social_mentions,
        "early_reviews"          : early_reviews,
        "marketing_spend"        : marketing_spend,
    })

cold_df = pd.DataFrame(cold_rows)
cold_df.to_csv("data/prerelease_data.csv", index=False)
print(f"  ✅ Saved data/prerelease_data.csv  ({len(cold_df)} rows)")

print("\n✅ Both datasets ready. Run: python main.py")
