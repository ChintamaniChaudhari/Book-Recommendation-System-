# 📚 AI Book Recommender System

A content-based recommendation engine built to find your next great read by understanding the *meaning* of books, not just their popularity. This project uses Python, Scikit-learn, and Streamlit to create an intelligent, interactive web app.

![Book Recommender System](https://github.com/user-attachments/assets/f59c7fd8-8228-485a-851a-2616137cea0a)
*(Replace the link above with a screenshot of your running application)*

---

## 📖 The Core Idea

The goal of this project was to build a recommendation system that could answer a simple, human question: "I'm in the mood for [X], what should I read?"

This required a system that could:
1.  Understand the **nuance** of a book's content (its themes, writing style, and story).
2.  Understand the **user's intent** from a simple, free-text query.
3.  **Bridge the gap** between the user's query and the book's content to provide relevant, high-quality recommendations.

The chosen dataset (`Best_Books_Ever.csv`) was perfect for this, as it contained rich text descriptions and genres, but lacked individual user ratings. This steered the project away from *Collaborative Filtering* (recommending what similar users liked) and fully towards **Content-Based Filtering** (recommending what is textually similar).

---

## 🧠 Core Logic & Methodology

The "brain" of this application is a two-part system that quantifies and compares text. Here's a step-by-step breakdown of the logic.

### 1. The Challenge: How Do You Compare a "Query" to a "Book"?

A computer can't "read" a book's description or a user's query. Our first challenge was to convert all this text into a format a machine could understand and compare: **numbers**.

### 2. The Solution: Vectorization using TF-IDF

We first create a "profile" for each of the 5,000 books in our database. This profile isn't just a simple word count; it's a vector that represents the *essence* of the book.

1.  **Creating "Tags":** For each book, we combine all its descriptive text (`description`, `genres`, `author`) into a single, massive string.
2.  **Vectorizing with TF-IDF:** We use **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert this `tags` string into a numerical vector.

**Why TF-IDF?** It's smarter than a simple word count.
* It gives *less weight* to common, useless words (like "the", "and", "a").
* It gives *more weight* to words that are **frequent in a single book** but **rare across all other books**.
* For example, the word "dystopian" would get a very high score for *The Hunger Games*, making it a key identifying feature. The word "book" would get a low score, as it appears everywhere.

At the end of this step, we have a **Book Matrix** (`(5000, 5000)`) where each row is a book, and each column is the TF-IDF score for a specific important word.

### 3. The "Similarity Brain": Cosine Similarity

Now that all 5,000 books are represented as vectors, we need a way to measure how "similar" they are to each other. We use **Cosine Similarity**.

This mathematical function measures the cosine of the angle between two vectors.
* **A score of 1.0:** The vectors are identical (the books are the same).
* **A score of 0.9:** The vectors are very closely aligned (the books are very similar).
* **A score of 0.1:** The vectors are almost perpendicular (the books are very different).

We pre-calculate the similarity of *every book to every other book*, creating a 5000x5000 **Similarity Matrix**. This matrix is our "brain"—it's a complete lookup table of how similar any two books are. This is saved as `cosine_similarity.npy`.

---

## 💡 How the App Delivers Recommendations

This is the most clever part of the logic. We use a **two-step recommendation process** to act as a "search engine" for books.

### Step 1: The Query-to-Book Match

When you (the user) submit your query—"I'm in the mood for a classic mystery on a journey"—the app does the following:

1.  It treats your query string as a **new, single document**.
2.  It uses the *same TF-IDF model* to convert your query into a **Query Vector**.
3.  It calculates the Cosine Similarity of your **Query Vector** against all **5,000 Book Vectors** from our matrix.
4.  It finds the *one* book in the entire database that has the highest similarity score to your query. Let's say it's **"Murder on the Orient Express"**.

### Step 2: The Book-to-Books Match

The app *doesn't* recommend "Murder on the Orient Express." Instead, it thinks, "The user is looking for something like 'Murder on the Orient Express'."

1.  It now looks up "Murder on the Orient Express" in our pre-calculated **Similarity Matrix** (the `cosine_similarity.npy` "brain").
2.  It retrieves the row for that book, which contains its similarity scores to all 4,999 other books.
3.  It sorts this list and picks the **Top 3 books** with the highest scores.
4.  These three *new* books (e.g., "And Then There Were None," "The Mysterious Affair at Styles") are what it presents to you as the final recommendation.

This two-step process allows the app to find not just what you *literally* typed, but to understand the *vibe* of your request and find other books that share that same vibe.

---

## ✨ Key Features

* **Interactive UI:** A beautiful, responsive web app built with Streamlit, featuring a custom background and "card" layout.
* **Content-Based Filtering:** Recommends books by analyzing their text content (descriptions, genres, authors).
* **Intelligent Querying:** Uses a two-step TF-IDF and Cosine Similarity model to find the best-matching books.
* **Multi-Criteria Search:** Filter by mood, story type, length, author, and a free-text "what's on your mind" field.
* **Self-Contained:** The final `app.py` is a single, all-in-one script with cached functions for high performance.

---

![Sample Output 1](https://github.com/user-attachments/assets/e6e10caa-95ee-4a85-befe-2233a96e262b)
![Sample Output 2](https://github.com/user-attachments/assets/957b42ec-1d4c-4711-8499-219b644dbd73)

## 🛠️ Built With

* **Backend:** Python
* **Web App:** Streamlit
* **Data Manipulation:** Pandas & NumPy
* **ML Model:** Scikit-learn (TF-IDF & Cosine Similarity)

---

## 🚀 Getting Started

*(This project requires a one-time data processing step before the app can be run.)*

### Prerequisites

You need to have **Python 3.8+** and `pip` installed.

### Installation & Setup

1.  **Clone the repo** (or just add your files to a new directory):
    ```bash
    git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
    cd your-repo-name
    ```

2.  **Install the required libraries:**
    ```bash
    pip install streamlit pandas numpy scikit-learn
    ```

3.  **Get the Data:**
    * Download the dataset `books_1.Best_Books_Ever.csv` from https://zenodo.org/records/4265096.
    * Place this `books_1.Best_Books_Ever.csv` file in the **same directory** as the Python scripts.

### Running the Application

This is a two-step process. You only need to run Step 1 **once**.

**Step 1: Process the Data & Build the Model**

First, you need to run `process_data.py`. This script will load the 52,000+ books, process them, build the similarity model, and save two new files: `processed_books.csv` and `cosine_similarity.npy`.

```bash
python process_data.py
