import pandas as pd
from collections import Counter
import stanza # Best-in-class for Marathi POS/NER
from nltk.util import ngrams
import json

# 1. INITIALIZE MARATHI NLP PIPELINE
# Stanza supports Marathi (mr) and is more accurate than basic regex
stanza.download('mr')
nlp = stanza.Pipeline('mr', processors='tokenize,pos,ner')

# 2. DOMAIN-SPECIFIC EMOTION LEXICON (Sample Dictionary)
marathi_emotion_dict = {
    "आनंद": "Joy", "उत्तम": "Joy", "छान": "Joy",
    "वाईट": "Sadness", "दुःख": "Sadness",
    "राग": "Anger", "चिड": "Anger",
    "धोका": "Fear", "भीती": "Fear"
}

def develop_resources(text_list):
    ner_list = []
    pos_dict = Counter()
    all_tokens = []
    emotion_hits = []

    print("Processing Marathi text for resource development...")

    for text in text_list:
        doc = nlp(text)
        
        # A. NER & POS Extraction
        for sent in doc.sentences:
            for word in sent.words:
                all_tokens.append(word.text)
                # Count POS Tags (e.g., how many Nouns, Verbs)
                pos_dict[f"{word.text} ({word.upos})"] += 1
            
            # Extract Named Entities (Names, Locations)
            for ent in sent.ents:
                ner_list.append({"Entity": ent.text, "Type": ent.type})

        # B. Domain-Specific Emotion Mapping
        for word in text.split():
            if word in marathi_emotion_dict:
                emotion_hits.append({"Word": word, "Emotion": marathi_emotion_dict[word]})

    # C. N-Gram Generation (Bigrams)
    marathi_bigrams = list(ngrams(all_tokens, 2))
    bigram_freq = Counter(marathi_bigrams)
    # Using 'utf_8_sig' ensures that Excel recognizes the Marathi characters
    encoding_setting = "utf_8_sig"
    # --- 3. SAVE RESOURCES (The actual "Dictionary" files) ---
    
    # Save NER Dictionary
    df1 = pd.DataFrame(ner_list).drop_duplicates()
    print(df1)
    df1.to_csv("marathi_ner_dictionary.csv", index=False, encoding=encoding_setting)
    
    # Save POS Frequency Resource
    df2 = pd.DataFrame(pos_dict.items(), columns=['Word_POS', 'Count'])
    print(df2)
    df2.to_csv("marathi_pos_resource.csv", index=False, encoding=encoding_setting)
    
    # Save N-Gram Resource (Top 20 most common phrases)
    ngram_df = pd.DataFrame([{'Phrase': " ".join(k), 'Freq': v} for k, v in bigram_freq.most_common(20)])
    print(ngram_df)
    ngram_df.to_csv("marathi_ngram_dictionary.csv", index=False, encoding=encoding_setting)
    
    # Save Emotion Lexicon
    df3=pd.DataFrame(emotion_hits).drop_duplicates()
    print(df3)
    df3.to_csv("marathi_emotion_lexicon.csv", index=False, encoding=encoding_setting)

    print("✅ Resources Developed: NER, POS, N-Grams, and Emotion Dictionaries saved to CSV.")

# --- EXECUTION ---
sample_data = [
    "पुणे हे एक सुंदर शहर आहे.", 
    "सचिन तेंडुलकर क्रिकेटचा देव मानला जातो.",
    "मला आज खूप आनंद झाला आहे कारण हवामान छान आहे."
]

develop_resources(sample_data)