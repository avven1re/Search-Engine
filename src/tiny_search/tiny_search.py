import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TinySearch:
    
    def __init__(self, text_fields: list[str]):
            self.text_fields = text_fields
            self.matrices = {}
            self.vectorizers = {}
    
    def fit(self, records: list[dict], 
            vectorizer_params:dict | None = None):
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            raise TypeError("records must be a list of dicts")
        if not records:
            raise ValueError("records must not be empty")
        
        vectorizer_params = vectorizer_params or {}
        
        self.df = pd.DataFrame(records)
        self.shape = self.df.shape

        for f in self.text_fields:
            cv = TfidfVectorizer(**vectorizer_params)
            X = cv.fit_transform(self.df[f])
            self.matrices[f] = X
            self.vectorizers[f] = cv
        return self

    def search(self, query, n_results=10, boost={}, filters={}):
        score = np.zeros(len(self.df))

        for f in self.text_fields:
            b = boost.get(f, 1.0)
            q = self.vectorizers[f].transform([query])
            s = cosine_similarity(self.matrices[f], q).flatten()
            score = score + b * s

        for field, value in filters.items():
            mask = (self.df[field] == value).values
            score = score * mask

        idx = np.argsort(-score)[:n_results]
        results = self.df.iloc[idx]
        return results.to_dict(orient='records')