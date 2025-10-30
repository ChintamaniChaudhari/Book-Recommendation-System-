import streamlit as st
import pandas as pd
import numpy as np
import re
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import base64  # <-- ADDED IMPORT

# --- 1. UI Configuration & Styling ---

st.set_page_config(page_title="Book Recommender", layout="wide")

def set_styles():
    """
    Applies custom CSS for a beautiful UI, including a local background image.
    """
    
    # --- MODIFIED SECTION: Load Local Image ---
    # IMPORTANT: Change this to the path of your background image
    image_file_path = "StarryNight.jpeg" 
    
    try:
        with open(image_file_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode()
        # Create the data URL for the CSS
        background_image_data_url = f"data:image/jpeg;base64,{encoded_string}"
    
    except FileNotFoundError:
        st.error(f"Background image file not found: {image_file_path}. Using plain background.")
        background_image_data_url = "none"
    # --- END MODIFIED SECTION ---

    
    st.markdown(
        f"""
        <style>
        /* --- Main App Container --- */
        .stApp {{
            /* --- MODIFIED LINE: Use data URL --- */
            background-image: linear-gradient(rgba(0,0,0,0.65), rgba(0,0,0,0.65)), url("{background_image_data_url}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        /* --- Main Content Area --- */
        [data-testid="stMain"] > div:first-child {{
            background-color: rgba(0, 0, 0, 0.4);
            backdrop-filter: blur(3px);
            border-radius: 10px;
            padding: 2rem;
            margin-top: 1rem;
        }}

        /* --- Sidebar --- */
        [data-testid="stSidebar"] > div:first-child {{
            background-color: rgba(15, 15, 15, 0.7);
            backdrop-filter: blur(5px);
            border-radius: 10px;
        }}

        /* --- Text Styling (White) --- */
        h1, h2, h3, h4, h5, h6, p, li, .st-emotion-cache-16txtl3, .st-emotion-cache-1y4p8pa {{
            color: white !important;
        }}
        
        .stButton > button {{
            width: 100%;
            background-color: #4CAF50;
            color: white;
            border-radius: 5px;
            font-weight: bold;
        }}
        
        .stButton > button:hover {{
            background-color: #45a049;
            color: white;
            border: 1px solid #4CAF50;
        }}

        /* --- Widget Labels --- */
        label, .st-emotion-cache-1q8dd3c, .st-emotion-cache-16txtl3 {{
            color: #E0E0E0 !important;
            font-weight: 500;
        }}
        
        /* --- Book Card Styling --- */
        .book-card {{
            background-color: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 10px;
            padding: 1rem;
            height: 100%;
            transition: all 0.2s ease-in-out;
        }}
        
        .book-card:hover {{
            background-color: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.4);
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        }}
        
        .book-card img {{
            border-radius: 5px;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )

# --- 2. Helper Functions (Moved from recommendation_model.py) ---

def clean_text(text):
    """Cleans a single text string."""
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def clean_genres(genres_str):
    """Cleans the string representation of the genre list."""
    if pd.isna(genres_str):
        return ''
    return str(genres_str).replace('[', ' ').replace(']', ' ').replace("'", '').replace(',', ' ')

# --- 3. Caching: Load Data and Build Model (Self-Contained) ---

@st.cache_data
def load_data():
    """
    Loads and caches the processed data and similarity matrix.
    This runs only ONCE.
    """
    print("Cache miss: Loading data...")
    try:
        df_books = pd.read_csv('processed_books.csv')
        cosine_sim = np.load('cosine_similarity.npy')
        
        # --- Pre-process text data right after loading ---
        df_books['description'] = df_books['description'].fillna('')
        df_books['genres'] = df_books['genres'].fillna('')
        df_books['author'] = df_books['author'].fillna('')
        df_books['genres_cleaned'] = df_books['genres'].apply(clean_genres)
        df_books['tags'] = df_books['description'] + ' ' + df_books['genres_cleaned'] + ' ' + df_books['author']
        df_books['tags_cleaned'] = df_books['tags'].apply(clean_text)
        
        return df_books, cosine_sim
    except FileNotFoundError:
        st.error("Error: Could not find 'processed_books.csv' or 'cosine_similarity.npy'.")
        st.error("Please run 'process_data.py' first to generate the model files.")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred on loading data: {e}")
        st.stop()

@st.cache_resource
def build_model(_df_books):
    """
    Builds and caches the TF-IDF vectorizer and matrix.
    This runs only ONCE.
    """
    print("Cache miss: Building model...")
    try:
        tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        tfidf_matrix = tfidf.fit_transform(_df_books['tags_cleaned'])
        return tfidf, tfidf_matrix
    except Exception as e:
        st.error(f"An error occurred building the model: {e}")
        st.stop()

# --- 4. Core Recommendation Function (Self-Contained) ---

def get_recommendations(df, cosine_sim, tfidf, tfidf_matrix, mood="any", interest="any", onYourMind="", length="any", authorType="any", top_n=3):
    """
    Finds the top N most similar books based on user's query.
    """
    query_parts = [q for q in [mood, interest, onYourMind, length, authorType] if str(q).lower() != 'any' and str(q).strip() != '']
    
    if not query_parts:
        # Fallback: return top-rated books instead
        st.info("No specific query entered. Showing the most popular books.")
        return df.sort_values(by='rating', ascending=False).head(top_n)

    query_string = " ".join(query_parts)
    st.write(f"**Your Query:** *'{query_string}'*")
    
    cleaned_query = clean_text(query_string)
    query_vector = tfidf.transform([cleaned_query])
    query_sim_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    
    best_match_index = np.argmax(query_sim_scores)
    
    if query_sim_scores[best_match_index] == 0:
        return pd.DataFrame(columns=df.columns) # Return empty

    best_matching_book_title = df.iloc[best_match_index]['title']
    st.write(f"**Finding books similar to:** *'{best_matching_book_title}'*")

    sim_scores_for_best_match = list(enumerate(cosine_sim[best_match_index]))
    sorted_scores = sorted(sim_scores_for_best_match, key=lambda x: x[1], reverse=True)
    top_indices = [i[0] for i in sorted_scores[1:top_n+1]]
    
    return df.iloc[top_indices]

# --- 5. Main App Execution ---

# Apply the custom styles
set_styles()

st.title("📚 AI Book Recommender")
# --- FIXED LINE: Removed st.secrets call ---
st.write(f"Hello Chintamani! Tell us what you're in the mood for, and we'll find your next great read!")

# Load the data and model
df_books, cosine_sim = load_data()
tfidf, tfidf_matrix = build_model(df_books)

# --- Sidebar Form ---
st.sidebar.header("Find Your Next Book")

mood = st.sidebar.selectbox(
    "What's your mood?",
    ('any', 'Adventurous', 'Reflective', 'Emotional', 'Humorous', 'Mysterious', 'Tense', 'Romantic', 'Dark')
)
interest = st.sidebar.selectbox(
    "What kind of story?",
    ('any', 'Action', 'Classic', 'Fantasy', 'Sci-Fi', 'Romance', 'History', 'Thriller', 'Dystopian')
)
length = st.sidebar.selectbox(
    "How long of a book?",
    ('any', 'short read', 'medium read', 'epic read')
)
authorType = st.sidebar.selectbox(
    "Author Type?",
    ('any', 'well-known author', 'new author', 'classic author')
)
onYourMind = st.sidebar.text_area(
    "What's on your mind? (Be specific!)",
    placeholder="e.g., 'a story about a journey' or 'a classic mystery'"
)

# --- Get Recommendations ---
if st.sidebar.button("Get Recommendations"):
    
    with st.spinner("Finding the perfect books for you..."):
        recommendations = get_recommendations(
            df_books, cosine_sim, tfidf, tfidf_matrix,
            mood=mood.lower(),
            interest=interest.lower(),
            onYourMind=onYourMind.lower(),
            length=length.lower(),
            authorType=authorType.lower(),
            top_n=3
        )

    st.success("Here are your top 3 recommendations!")

    if recommendations is not None and not recommendations.empty:
        cols = st.columns(3)
        for idx, col in enumerate(cols):
            if idx < len(recommendations):
                book = recommendations.iloc[idx]
                
                with col:
                    # Use markdown to inject our custom card class
                    st.markdown('<div class="book-card">', unsafe_allow_html=True)
                    
                    if book['coverImg'] and str(book['coverImg']).startswith('http'):
                        st.image(book['coverImg'], use_container_width=True, caption=f"Rating: {book['rating']:.2f}")
                    else:
                        st.image("https://placehold.co/300x400/667/FFF?text=No+Cover", use_container_width=True, caption=f"Rating: {book['rating']:.2f}")
                    
                    st.subheader(book['title'])
                    st.write(f"**by {book['author']}**")
                    
                    desc = str(book['description'])
                    if len(desc) > 150:
                        desc = desc[:150] + "..."
                    st.caption(desc)
                    
                    try:
                        genres_list = eval(book['genres'])
                        if genres_list:
                            st.write(f"**Genres:** {', '.join(genres_list[:3])}")
                    except Exception:
                        pass
                    
                    st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("We couldn't find a strong match for your query. Try being a little more general!")
else:
    st.info("Use the form on the left to get your book recommendations.")
