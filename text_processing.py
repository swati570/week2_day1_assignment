import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from collections import Counter

# Ensure all required NLTK resources are available
resources = [
    'punkt',
    'punkt_tab',
    'stopwords',
    'averaged_perceptron_tagger',
    'averaged_perceptron_tagger_eng'  # New in latest NLTK
]

for resource in resources:
    try:
        # Punkt tokenizer files are stored in tokenizers/, others in corpora/ or taggers/
        if 'punkt' in resource:
            nltk.data.find(f'tokenizers/{resource}')
        elif 'tagger' in resource:
            nltk.data.find(f'taggers/{resource}')
        else:
            nltk.data.find(f'corpora/{resource}')
    except LookupError:
        print(f"🔽 Downloading missing resource: {resource}")
        nltk.download(resource)

# 1. Sample paragraph from a news article
text = """The Indian Space Research Organisation successfully launched 
its latest weather satellite from Sriharikota today. Scientists believe 
this mission will improve weather predictions significantly."""

# 2. Tokenization
tokens = word_tokenize(text)

# 3. Remove stopwords & non-alphabetic tokens
stop_words = set(stopwords.words("english"))
filtered_tokens = [word for word in tokens if word.lower() not in stop_words and word.isalpha()]

# 4. POS tagging
pos_tags = nltk.pos_tag(filtered_tokens)

# 5. Count nouns, verbs, adjectives
pos_counts = Counter(tag for _, tag in pos_tags)
noun_count = sum(count for tag, count in pos_counts.items() if tag.startswith("NN"))
verb_count = sum(count for tag, count in pos_counts.items() if tag.startswith("VB"))
adj_count = sum(count for tag, count in pos_counts.items() if tag.startswith("JJ"))

# 6. Print results
print("\n===== NLP Processing Results =====")
print("Original Text:\n", text)
print("\nTokens:\n", tokens)
print("\nFiltered Tokens (No Stopwords):\n", filtered_tokens)
print("\nPOS Tags:\n", pos_tags)
print(f"\nNoun Count: {noun_count}")
print(f"Verb Count: {verb_count}")
print(f"Adjective Count: {adj_count}")

