import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class KnowledgePyramid:
    def __init__(self, raw_text: str):
        """
        Initializes the Knowledge Pyramid for a given text chunk.
        Layers:
        1. Raw Text
        2. Chunk Summary
        3. Category/Theme Label
        4. Distilled Knowledge (Keywords)
        """
        self.raw_text = raw_text
        self.summary = self._generate_summary(raw_text)
        self.category = self._assign_category(raw_text)
        self.keywords = self._extract_keywords(raw_text)
        
    def _generate_summary(self, text: str, num_sentences: int = 2) -> str:
        """Placeholder summarization: extracts the first N sentences."""
        sentences = [s.strip() for s in text.replace('!', '.').replace('?', '.').split('.') if s.strip()]
        return ". ".join(sentences[:num_sentences]) + "." if sentences else text
    
    def _assign_category(self, text: str) -> str:
        """Rule-based category assignment."""
        text_lower = text.lower()
        categories = {
            "Math": ["equation", "calculate", "number", "sum", "math"],
            "Legal": ["law", "contract", "legal", "court", "clause"],
            "Tech/AI": ["algorithm", "model", "data", "machine learning", "ai", "system"],
            "Finance": ["revenue", "tax", "profit", "market", "finance"]
        }
        for category, keywords in categories.items():
            if any(kw in text_lower for kw in keywords):
                return category
        return "General"
        
    def _extract_keywords(self, text: str) -> str:
        """Distilled Knowledge: extracts simple keywords (mock implementation)."""
        words = text.lower().split()
        # Remove common stop words for our mockup
        stop_words = {"the", "and", "is", "in", "it", "to", "of", "a", "for", "on", "with"}
        filtered = [w for w in words if w.isalnum() and w not in stop_words]
        # Return top 5 frequent words
        freq = {}
        for w in filtered:
            freq[w] = freq.get(w, 0) + 1
        sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return ", ".join([w[0] for w in sorted_words[:5]])

    def __repr__(self):
        return (f"<KnowledgePyramid | Category: {self.category} | "
                f"Keywords: {self.keywords} | Summary: {self.summary[:50]}...>")

class DocumentIngestionSystem:
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        """
        chunk_size: characters per window limit
        overlap: character overlap between windows
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks = []
        self.pyramids = []
        
        # Scikit-learn tf-idf for retrieval
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None
        self.corpus = [] # Holds textual representation of each pyramid for matching
        
    def process_document(self, document_text: str):
        """Processes the full document with a sliding window strategy and builds the Knowledge Pyramid."""
        print("Starting ingestion pipeline...")
        # 1. Sliding Window Strategy
        start = 0
        doc_length = len(document_text)
        while start < doc_length:
            end = min(start + self.chunk_size, doc_length)
            chunk = document_text[start:end]
            self.chunks.append(chunk)
            
            # 2. Build Knowledge Pyramid for chunk
            pyramid = KnowledgePyramid(chunk)
            self.pyramids.append(pyramid)
            
            # Combine levels for robust retrieval context
            combined_context = f"{pyramid.category} {pyramid.keywords} {pyramid.summary} {pyramid.raw_text}"
            self.corpus.append(combined_context)
            
            start += (self.chunk_size - self.overlap)
        
        # 3. Build retrieval index
        if self.corpus:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)
        print(f"Ingestion complete. Generated {len(self.pyramids)} Knowledge Pyramids.")
        
    def retrieve_answer(self, query: str):
        """Retrieves the most relevant chunk/pyramid based on semantic similarity (TF-IDF + Cosine Sim)."""
        if self.tfidf_matrix is None or not self.pyramids:
            return "No documents ingested."
            
        print(f"\nEvaluating query: '{query}'")
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        if best_score == 0:
            return "No relevant information found."
            
        best_pyramid = self.pyramids[best_idx]
        
        return {
            "Match Index": best_idx,
            "Score": round(best_score, 4),
            "Relevant Category": best_pyramid.category,
            "Distilled Keywords": best_pyramid.keywords,
            "Summary": best_pyramid.summary,
            "Raw Text Snippet": best_pyramid.raw_text[:200] + "..."
        }

if __name__ == "__main__":
    # Sample usage
    sample_text = (
        "Artificial Intelligence (AI) and machine learning models are fundamentally transforming "
        "the way data is processed in tech companies. An algorithm works by finding patterns in data. "
        "Meanwhile, in legal contexts, AI is used to analyze contract clauses and court decisions to "
        "provide lawyers with predictive insights into legal battles. "
        "Financially, implementing these systems requires a high initial revenue investment but "
        "often leads to substantial long-term profit and tax efficiency in business operations. "
        "The mathematical foundations of these models rely heavily on linear algebra and calculus "
        "to calculate weight updates and sum the loss functions."
    )
    
    # Initialize ingestion system with smaller chunks to demonstrate the sliding window
    system = DocumentIngestionSystem(chunk_size=150, overlap=30)
    system.process_document(sample_text)
    
    queries = [
        "How is AI used in law and courts?",
        "What are the mathematical foundations?",
        "Does AI improve business profit and revenue?"
    ]
    
    for q in queries:
        result = system.retrieve_answer(q)
        print("-" * 40)
        for k, v in result.items():
            print(f"{k}: {v}")
