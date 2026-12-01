"""
UCS420 NLP ASSIGNMENT — ALL CONCEPTS IN ONE FILE
================================================

HOW TO USE
1. Install only the libraries needed for the section you want to run.
2. Run the required section independently.
3. For the TICKET ASSIGNMENT section, paste the ORIGINAL, UNCHANGED
   generate_dataset(), process_ticket(), TEST_LINES, and generated-ticket
   data from UCS420_LA9_Starter.ipynb in the marked area below.
4. Do not modify the teacher-provided generate_dataset() or process_ticket().

INSTALLATION (run in terminal)
------------------------------
pip install pandas nltk scikit-learn textblob wordcloud matplotlib
pip install tensorflow

NLTK DOWNLOADS (run once)
-------------------------
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

"""

# ================================================================
# COMMON IMPORTS — use only the imports needed by your chosen section
# ================================================================

import re
import string
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize


# ================================================================
# Q1 — LOWERCASE, CLEANING, TOKENIZATION, STOPWORDS, WORD FREQUENCY
# Required libraries: re, nltk
# ================================================================

Q1_PARAGRAPH = """
Artificial intelligence is one of my favorite areas of technology.
It helps computers learn from data and solve problems that usually
require human intelligence. AI is used in healthcare, education,
transportation, and entertainment. I find it interesting because
it can automate repetitive tasks and support better decisions.
However, responsible development is important to make AI fair and safe.
"""

def solve_q1():
    print("\nQ1: TEXT PREPROCESSING")

    # 1. Lowercase and remove punctuation using re
    cleaned_text = re.sub(r"[^\w\s]", "", Q1_PARAGRAPH.lower())
    print("\nCleaned text:\n", cleaned_text)

    # 2. Sentence and word tokenization
    sentences = sent_tokenize(Q1_PARAGRAPH)
    nltk_words = word_tokenize(cleaned_text)
    print("\nSentence tokens:", sentences)
    print("\nNLTK word tokens:", nltk_words)

    # 3. Compare Python split() and NLTK word_tokenize()
    python_words = cleaned_text.split()
    print("\nPython split():", python_words)
    print("NLTK word_tokenize():", nltk_words)
    print("split() separates on whitespace; word_tokenize() applies language-aware tokenization.")

    # 4. Remove stopwords
    stop_words = set(stopwords.words("english"))
    filtered_words = [w for w in nltk_words if w.isalpha() and w not in stop_words]
    print("\nWords after stopword removal:", filtered_words)

    # 5. Frequency distribution excluding stopwords
    frequency = nltk.FreqDist(filtered_words)
    print("\nWord frequency:")
    for word, count in frequency.most_common():
        print(word, ":", count)


# ================================================================
# Q2 — REGEX EXTRACTION, STOPWORDS, STEMMING AND LEMMATIZATION
# Required libraries: re, nltk
# ================================================================

def solve_q2():
    from nltk.stem import PorterStemmer
    from nltk.stem import WordNetLemmatizer

    print("\nQ2: STEMMING AND LEMMATIZATION")
    text = Q1_PARAGRAPH.lower()

    # 1. Extract alphabet-only words
    words = re.findall(r"\b[a-zA-Z]+\b", text)
    print("\nAlphabet-only words:", words)

    # 2. Remove stopwords
    stop_words = set(stopwords.words("english"))
    filtered = [w for w in words if w not in stop_words]
    print("\nAfter stopword removal:", filtered)

    # 3. Porter stemming
    porter = PorterStemmer()
    stemmed = [porter.stem(w) for w in filtered]
    print("\nPorter stems:", stemmed)

    # 4. WordNet lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized = [lemmatizer.lemmatize(w) for w in filtered]
    print("\nWordNet lemmas:", lemmatized)

    # 5. Compare
    print("\nWord-by-word comparison:")
    for original, stem, lemma in zip(filtered, stemmed, lemmatized):
        print(f"{original:18} -> stem: {stem:15} lemma: {lemma}")

    print("\nStemming mechanically chops/changes word endings; lemmatization returns "
          "a meaningful dictionary base form. Use stemming for fast information "
          "retrieval; prefer lemmatization when linguistic meaning matters.")


# ================================================================
# Q3 — BAG OF WORDS AND TF-IDF FOR THREE SHORT TEXTS
# Required libraries: scikit-learn
# ================================================================

def solve_q3():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    documents = [
        "Artificial intelligence helps machines learn patterns and make predictions.",
        "Blockchain stores records securely using distributed digital ledgers.",
        "Artificial intelligence can analyze data while blockchain protects records."
    ]

    print("\nQ3: BAG OF WORDS AND TF-IDF")

    # Bag of Words
    bow = CountVectorizer()
    bow_matrix = bow.fit_transform(documents)
    print("\nBag of Words vocabulary:", bow.get_feature_names_out())
    print("Bag of Words matrix:\n", bow_matrix.toarray())

    # TF-IDF
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(documents)
    terms = tfidf.get_feature_names_out()
    print("\nTF-IDF matrix:\n", tfidf_matrix.toarray())

    # Top 3 TF-IDF terms for each text
    print("\nTop 3 keywords in each text:")
    for i, row in enumerate(tfidf_matrix.toarray()):
        top_indices = row.argsort()[::-1][:3]
        top_terms = [(terms[j], round(row[j], 3)) for j in top_indices]
        print(f"Text {i + 1}: {top_terms}")


# ================================================================
# Q4 — JACCARD AND COSINE SIMILARITY
# Required libraries: re, nltk, scikit-learn
# ================================================================

def solve_q4():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    text1 = """
    Artificial intelligence enables computers to learn from data.
    It recognizes patterns and supports automated decisions.
    AI is used in healthcare, education, and transportation.
    """

    text2 = """
    Blockchain is a distributed system for storing digital records.
    It links data in secure blocks across multiple computers.
    Blockchain is used in finance, supply chains, and identity systems.
    """

    print("\nQ4: TEXT SIMILARITY")

    # Preprocess and tokenize
    def preprocess(text):
        text = re.sub(r"[^\w\s]", " ", text.lower())
        tokens = word_tokenize(text)
        sw = set(stopwords.words("english"))
        return [w for w in tokens if w.isalpha() and w not in sw]

    tokens1 = preprocess(text1)
    tokens2 = preprocess(text2)
    set1, set2 = set(tokens1), set(tokens2)

    print("Text 1 tokens:", tokens1)
    print("Text 2 tokens:", tokens2)

    # a. Jaccard similarity
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    jaccard = len(intersection) / len(union) if union else 0
    print("\nJaccard similarity:", round(jaccard, 4))

    # b. Cosine similarity using TF-IDF
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([text1, text2])
    cosine = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    print("Cosine similarity:", round(float(cosine), 4))

    # c. Interpretation
    print("\nJaccard compares shared unique words and ignores frequency/importance. "
          "TF-IDF cosine considers weighted terms and is usually more informative "
          "when common words and term importance differ.")


# ================================================================
# Q5 — SENTIMENT ANALYSIS AND WORD CLOUD
# Required libraries: textblob, wordcloud, matplotlib
# ================================================================

def solve_q5():
    from textblob import TextBlob
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt

    reviews = [
        "The product is excellent, easy to use, and works perfectly.",
        "I love the quality and the delivery was very fast.",
        "The product is disappointing and stopped working quickly.",
        "The service was terrible and customer support was unhelpful.",
        "The product arrived today. It is a standard model."
    ]

    print("\nQ5: SENTIMENT ANALYSIS")
    positive_reviews = []

    for review in reviews:
        analysis = TextBlob(review).sentiment
        polarity = analysis.polarity
        subjectivity = analysis.subjectivity

        if polarity > 0:
            label = "Positive"
            positive_reviews.append(review)
        elif polarity < 0:
            label = "Negative"
        else:
            label = "Neutral"

        print("\nReview:", review)
        print("Polarity:", round(polarity, 3))
        print("Subjectivity:", round(subjectivity, 3))
        print("Sentiment:", label)

    # Word cloud from positive reviews only
    if positive_reviews:
        positive_text = " ".join(positive_reviews)
        cloud = WordCloud(width=900, height=450, background_color="white").generate(positive_text)
        plt.figure(figsize=(12, 6))
        plt.imshow(cloud, interpolation="bilinear")
        plt.axis("off")
        plt.title("Word Cloud — Positive Reviews")
        plt.show()


# ================================================================
# Q6 — KERAS TOKENIZER, SEQUENCES, LSTM AND TEXT GENERATION
# Required library: tensorflow
# ================================================================

def solve_q6():
    import numpy as np
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, LSTM, Dense

    training_text = """
    Artificial intelligence is changing the modern world.
    Machines learn from examples and discover useful patterns.
    Data helps intelligent systems make better predictions.
    Students use technology to learn new skills.
    Responsible innovation can improve healthcare and education.
    Technology should support people and solve real problems.
    """

    print("\nQ6: LSTM TEXT GENERATION")

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([training_text])
    total_words = len(tokenizer.word_index) + 1
    sequences = []

    for line in training_text.strip().split("\n"):
        line_sequences = tokenizer.texts_to_sequences([line.strip()])[0]
        for i in range(1, len(line_sequences)):
            sequences.append(line_sequences[:i + 1])

    max_len = max(len(seq) for seq in sequences)
    sequences = pad_sequences(sequences, maxlen=max_len, padding="pre")

    X = sequences[:, :-1]
    y = sequences[:, -1]
    y = np.eye(total_words)[y]

    model = Sequential([
        Embedding(total_words, 32, input_length=max_len - 1),
        LSTM(64),
        Dense(total_words, activation="softmax")
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(X, y, epochs=150, verbose=0)
    print("Model training completed.")

    def generate_text(seed, next_words=12):
        result = seed
        for _ in range(next_words):
            seq = tokenizer.texts_to_sequences([result])[0]
            seq = pad_sequences([seq], maxlen=max_len - 1, padding="pre")
            predicted = int(np.argmax(model.predict(seq, verbose=0), axis=1)[0])
            output_word = next((w for w, idx in tokenizer.word_index.items() if idx == predicted), "")
            if not output_word:
                break
            result += " " + output_word
        return result

    print("\nGenerated line 1:", generate_text("artificial"))
    print("Generated line 2:", generate_text("technology"))
    print("Generated line 3:", generate_text("data"))


# ================================================================
# Q7 — TEXT CLASSIFICATION USING TF-IDF AND NAIVE BAYES
# Required libraries: nltk, scikit-learn
# NOTE: Replace/add examples if your teacher supplied a labelled dataset.
# ================================================================

def solve_q7():
    from nltk.stem import WordNetLemmatizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report
    )

    texts = [
        "I love this product it is excellent",
        "Amazing quality and very useful",
        "This is a wonderful service",
        "The product is fantastic and reliable",
        "I hate this product it is terrible",
        "Very poor quality and disappointing",
        "The service is awful and slow",
        "This product is useless and bad",
        "The delivery was quick and the item is good",
        "I am happy with the purchase",
        "The item is broken and I am unhappy",
        "Worst experience and very bad support"
    ]
    labels = [
        "Positive", "Positive", "Positive", "Positive",
        "Negative", "Negative", "Negative", "Negative",
        "Positive", "Positive", "Negative", "Negative"
    ]

    print("\nQ7: TEXT CLASSIFICATION")

    sw = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    def clean_text(text):
        text = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
        tokens = word_tokenize(text)
        return " ".join(
            lemmatizer.lemmatize(token)
            for token in tokens
            if token not in sw and token.isalpha()
        )

    cleaned_texts = [clean_text(t) for t in texts]
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        cleaned_texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    classifier = MultinomialNB()
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions, average="weighted", zero_division=0))
    print("Recall:", recall_score(y_test, predictions, average="weighted", zero_division=0))
    print("F1-score:", f1_score(y_test, predictions, average="weighted", zero_division=0))
    print("\nConfusion matrix:\n", confusion_matrix(y_test, predictions, labels=["Negative", "Positive"]))
    print("\nClassification report:\n", classification_report(y_test, predictions, zero_division=0))


# ================================================================
# TICKET ASSIGNMENT — UCS420_LA9_STARTER.IPYNB
# Required libraries: pandas, nltk, matplotlib
#
# IMPORTANT:
# Paste the ORIGINAL starter notebook definitions/data here unchanged:
#   - generate_dataset()
#   - process_ticket()
#   - TEST_LINES
#   - generated ticket collection (14 tickets, T01–T14)
#
# Do not recreate or modify process_ticket(). The analysis below assumes:
#   tickets is a dictionary like {"T01": "raw ticket text", ...}
#   process_ticket(raw_text) returns a dictionary containing keys:
#       sentences, tokens, punctuation_tokens, stopwords, unique_tokens,
#       final_tokens
# If your starter notebook uses different variable/key names, map them in
# the small adapter below without changing the original function.
# ================================================================

def solve_ticket_assignment(tickets, TEST_LINES, process_ticket):
    import pandas as pd
    import matplotlib.pyplot as plt
    from nltk.tokenize import RegexpTokenizer
    from nltk.stem import PorterStemmer, LancasterStemmer, RegexpStemmer, WordNetLemmatizer
    from nltk import pos_tag

    print("\nTICKET ASSIGNMENT")

    # ---------- 1. PREPROCESSING SUMMARY ----------
    rows = []
    processed = {}

    for ticket_id, raw_text in tickets.items():
        result = process_ticket(raw_text)
        processed[ticket_id] = result

        # Expected keys from the assignment's process_ticket output.
        # Adjust only these key mappings if the starter notebook uses other names.
        sentences = result["sentences"]
        tokens = result["tokens"]
        punctuation_tokens = result["punctuation_tokens"]
        stopword_tokens = result["stopwords"]
        final_tokens = result["final_tokens"]

        rows.append({
            "Ticket": ticket_id,
            "Sentences": len(sentences),
            "Tokens": len(tokens),
            "Punctuation tokens": len(punctuation_tokens),
            "Stopwords": len(stopword_tokens),
            "Unique tokens": len(set(tokens)),
            "Final tokens": len(final_tokens)
        })

    summary = pd.DataFrame(rows)
    count_columns = [
        "Sentences", "Tokens", "Punctuation tokens", "Stopwords",
        "Unique tokens", "Final tokens"
    ]
    total_row = {"Ticket": "TOTAL"}
    for col in count_columns:
        total_row[col] = summary[col].sum()
    summary = pd.concat([summary, pd.DataFrame([total_row])], ignore_index=True)
    print("\nTicket preprocessing table:\n", summary.to_string(index=False))

    # Display details for one ticket
    selected_id = next(iter(tickets))
    selected = processed[selected_id]
    print(f"\nSelected ticket: {selected_id}")
    print("Actual tokens:", selected["tokens"])
    print("Punctuation tokens:", selected["punctuation_tokens"])
    print("Stopwords:", selected["stopwords"])
    print("Final tokens:", selected["final_tokens"])

    # ---------- 2. REGEX EXTRACTION AND REPLACEMENT ----------
    print("\nREGEX EXTRACTION")
    all_raw_text = "\n".join(tickets.values())

    print("Words longer than 5 letters:",
          re.findall(r"\b[A-Za-z]{6,}\b", all_raw_text))
    print("Numbers/decimals/versions:",
          re.findall(r"\b\d+(?:\.\d+)+|\b\d+(?:,\d{3})*(?:\.\d+)?", all_raw_text))
    print("Capitalized words:",
          re.findall(r"\b[A-Z][a-zA-Z]*\b", all_raw_text))
    print("Words beginning with a vowel:",
          re.findall(r"\b[aeiouAEIOU][a-zA-Z]*\b", all_raw_text))

    email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    url_pattern = r"https?://[^\s]+|www\.[^\s]+"
    phone_pattern = r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)"

    replaced = re.sub(email_pattern, "<EMAIL>", all_raw_text)
    replaced = re.sub(url_pattern, "<URL>", replaced)
    replaced = re.sub(phone_pattern, "<PHONE>", replaced)
    print("\nText after PII replacement:\n", replaced)

    print("\nRun regex checks on TEST_LINES:")
    for line in TEST_LINES:
        print("\nOriginal:", line)
        print("Emails:", re.findall(email_pattern, line))
        print("URLs:", re.findall(url_pattern, line))
        print("Phones:", re.findall(phone_pattern, line))
        safe = re.sub(email_pattern, "<EMAIL>", line)
        safe = re.sub(url_pattern, "<URL>", safe)
        safe = re.sub(phone_pattern, "<PHONE>", safe)
        print("Replaced:", safe)

    # ---------- 3. CUSTOM TOKENIZATION ----------
    # Order matters: URLs/emails/phones/versions/decimals are matched before
    # ordinary words, so their internal punctuation is preserved.
    pattern = (
        r"https?://[^\s]+|www\.[^\s]+|"
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
        r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}|"
        r"\d+(?:\.\d+){1,}|\d+(?:\.\d+)?%?|"
        r"[A-Za-z]+(?:['’][A-Za-z]+)+|"
        r"[A-Za-z]+(?:-[A-Za-z]+)+|"
        r"[A-Za-z]+|"
        r"[^\w\s]"
    )
    custom_tokenizer = RegexpTokenizer(pattern)

    print("\nCUSTOM TOKENIZER — TEST_LINES")
    for line in TEST_LINES:
        print("\nText:", line)
        print("Custom:", custom_tokenizer.tokenize(line))
        print("word_tokenize:", word_tokenize(line))

    print("\nCUSTOM TOKENIZER — TICKETS")
    for ticket_id, raw_text in tickets.items():
        print(ticket_id, ":", custom_tokenizer.tokenize(raw_text))

    print("\nDifferences: custom tokenization can preserve URLs/emails/phone numbers "
          "as one token; it can preserve decimals and software versions; and it "
          "keeps contractions and hyphenated expressions together. word_tokenize() "
          "often splits some of these into multiple tokens.")

    # ---------- 4. STEMMING AND LEMMATIZATION ----------
    final_tokens_all = []
    for result in processed.values():
        final_tokens_all.extend(result["final_tokens"])
    unique_final_tokens = sorted(set(str(t).lower() for t in final_tokens_all if str(t).isalpha()))

    porter = PorterStemmer()
    lancaster = LancasterStemmer()
    # Example suffix selected because words such as "connected" and "automated"
    # may occur in ticket text. Confirm these examples against your own tickets.
    regexp_stemmer = RegexpStemmer("ing|ed|es|s$", min=4)
    lemma = WordNetLemmatizer()

    def penn_to_wordnet(tag):
        if tag.startswith("J"):
            return "a"
        if tag.startswith("V"):
            return "v"
        if tag.startswith("N"):
            return "n"
        if tag.startswith("R"):
            return "r"
        return "n"

    tagged = pos_tag(unique_final_tokens)
    pos_map = {word: penn_to_wordnet(tag) for word, tag in tagged}

    difference_rows = []
    for word in unique_final_tokens:
        p = porter.stem(word)
        l = lancaster.stem(word)
        r = regexp_stemmer.stem(word)
        w = lemma.lemmatize(word, pos=pos_map.get(word, "n"))
        if len({p, l, r, w}) > 1:
            difference_rows.append({
                "Original": word,
                "Porter": p,
                "Lancaster": l,
                "Regexp": r,
                "WordNet lemma": w
            })

    print("\nSTEMMING/LEMMATIZATION — WORDS WITH DIFFERENT OUTPUTS")
    print(pd.DataFrame(difference_rows).to_string(index=False))

    # ---------- 5. CORPUS STATISTICS ----------
    S1 = []
    for result in processed.values():
        S1.extend(result["tokens"])

    S2 = [t for t in S1 if not all(ch in string.punctuation for ch in str(t))]
    S3 = final_tokens_all
    S4 = [porter.stem(str(t).lower()) for t in S3]

    def corpus_stats(name, tokens):
        total = len(tokens)
        unique = len(set(tokens))
        ttr = unique / total if total else 0
        return {
            "Corpus": name,
            "Total tokens": total,
            "Unique tokens": unique,
            "TTR": round(ttr, 4)
        }

    stats = pd.DataFrame([
        corpus_stats("S1: all tokens", S1),
        corpus_stats("S2: without punctuation", S2),
        corpus_stats("S3: final tokens", S3),
        corpus_stats("S4: Porter stems", S4)
    ])
    print("\nCORPUS STATISTICS:\n", stats.to_string(index=False))

    print("\nTOP 10 WORDS — S1")
    print(Counter(S1).most_common(10))
    print("\nTOP 10 WORDS — S3")
    print(Counter(S3).most_common(10))

    # Zipf-style log(rank) vs log(frequency) plot for S3
    frequencies = sorted(Counter(S3).values(), reverse=True)
    ranks = list(range(1, len(frequencies) + 1))
    plt.figure(figsize=(8, 5))
    plt.plot([__import__("math").log(r) for r in ranks],
             [__import__("math").log(f) for f in frequencies], marker="o")
    plt.xlabel("log(Rank)")
    plt.ylabel("log(Frequency)")
    plt.title("Log(Rank) vs Log(Frequency) for S3")
    plt.grid(True)
    plt.show()

    # Top five bigrams
    def top_bigrams(tokens, n=5):
        bigrams = list(nltk.bigrams(tokens))
        return Counter(bigrams).most_common(n)

    print("\nTOP 5 BIGRAMS — S1")
    print(top_bigrams(S1))
    print("\nTOP 5 BIGRAMS — S3")
    print(top_bigrams(S3))


# ================================================================
# RUN SELECTED SECTIONS
# Uncomment only the section(s) you want to execute.
# ================================================================

# solve_q1()
# solve_q2()
# solve_q3()
# solve_q4()
# solve_q5()
# solve_q6()
# solve_q7()

# After pasting the original starter notebook definitions and data:
# solve_ticket_assignment(tickets, TEST_LINES, process_ticket)
