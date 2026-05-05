import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

class PhishTokenizer:
    def __init__(self, max_url_len=200, max_html_len=5000):
        self.max_url_len = max_url_len
        self.max_html_len = max_html_len
        self.tokenizer = Tokenizer(char_level=True, lower=True)

    def fit(self, texts):
        self.tokenizer.fit_on_texts(texts)

    def transform(self, texts, maxlen):
        sequences = self.tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=maxlen, padding='post')

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.tokenizer, f)