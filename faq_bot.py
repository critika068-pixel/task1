import sys

# Check for libraries first
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("\n[ERROR] Library missing! Please run: pip install scikit-learn")
    sys.exit()

# FAQ Knowledge Base
faq_data = {
    "what is your name?": "I am the Gemini FAQ Assistant.",
    "how do i reset my password?": "Click 'Forgot Password' on the login page.",
    "is this service free?": "Yes, basic access is free.",
    "how can i contact support?": "Reach us at support@example.com."
}

def run_bot():
    questions = list(faq_data.keys())
    vectorizer = TfidfVectorizer()

    print("\n" + "="*40)
    print("AI BOT IS NOW WAITING FOR YOU")
    print("Type your question and press ENTER")
    print("Type 'exit' to close the program")
    print("="*40 + "\n")

    while True:
        # The program STOPS here and waits for your typing
        try:
            user_input = input("QUESTION >> ").strip().lower()
        except EOFError:
            break

        if user_input in ['exit', 'quit']:
            print("BOT: Goodbye!")
            break

        if not user_input:
            continue

        # AI Calculation
        all_texts = questions + [user_input]
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
        
        best_match_idx = similarities.argmax()
        score = similarities[0][best_match_idx]

        if score > 0.2:
            print(f"ANSWER  >> {faq_data[questions[best_match_idx]]}")
            print(f"(Match Confidence: {score:.2f})")
        else:
            print("ANSWER  >> I'm not sure. Please try asking about 'name' or 'password'.")
        print("-" * 20)

if __name__ == "__main__":
    run_bot()