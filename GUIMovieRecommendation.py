import tkinter as tk
from tkinter import messagebox
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Movie Dataset
# -----------------------------
movies = [
    {"title": "KGF Chapter 1", "description": "action crime drama thrilling fight power"},
    {"title": "Govindaya Namaha", "description": "comedy funny romantic drama light-hearted"},
    {"title": "Drishya", "description": "crime drama emotional suspense family"},
    {"title": "Rangitaranga", "description": "mystery thriller suspense investigation"},
    {"title": "Rambo", "description": "comedy light-hearted fun romantic"},
    {"title": "Kavaludaari", "description": "detective neo-noir thriller crime investigation"}
]

descriptions = [movie["description"] for movie in movies]

# Create TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(descriptions)


# -----------------------------
# AI Recommendation Function
# -----------------------------
def recommend_movies(user_text):
    user_tfidf = vectorizer.transform([user_text])
    similarity_scores = cosine_similarity(user_tfidf, tfidf_matrix).flatten()
    top_indices = similarity_scores.argsort()[::-1]

    recommendations = []
    for i in top_indices:
        if similarity_scores[i] > 0:
            recommendations.append(movies[i]["title"])

    return recommendations


# -----------------------------
# Tkinter GUI
# -----------------------------
def get_recommendation():
    user_input = entry.get().strip()

    if not user_input:
        messagebox.showwarning("Warning", "Please enter what kind of movie you want.")
        return

    results = recommend_movies(user_input)

    text_area.delete("1.0", tk.END)

    if results:
        text_area.insert(tk.END, "🎬 Recommended Movies:\n\n")
        for movie in results[:3]:  # Show Top 3
            text_area.insert(tk.END, f"✔ {movie}\n")
    else:
        text_area.insert(tk.END, "No strong match found. Try different words.")


# -----------------------------
# Window Setup
# -----------------------------
root = tk.Tk()
root.title("AI Movie Recommendation System")
root.geometry("500x450")
root.config(bg="#222")

title_label = tk.Label(root, text="🎬 AI Movie Recommendation",
                       font=("Arial", 18, "bold"), fg="white", bg="#222")
title_label.pack(pady=10)

instruction = tk.Label(root, text="Type something like:\n"
                                  "➡ funny movie\n➡ crime thriller\n➡ emotional drama",
                       font=("Arial", 10), fg="lightgray", bg="#222")
instruction.pack()

entry = tk.Entry(root, font=("Arial", 14), width=35, bd=3)
entry.pack(pady=10)

btn = tk.Button(root, text="Get Recommendations", font=("Arial", 12, "bold"),
                bg="orange", fg="black", command=get_recommendation)
btn.pack(pady=10)

text_area = tk.Text(root, font=("Arial", 12), height=12, width=55, bg="#333",
                    fg="white", wrap="word")
text_area.pack(pady=10)

root.mainloop()
