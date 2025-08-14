# Semantic Similarity with Word Embeddings

## Overview
WikiWord2Vec is a Python project designed to analyse Wikipedia text and compute semantic similarity between words using Word2Vec embeddings. The project applies modern natural language processing techniques, including tokenization, lemmatization, stop word removal, and Skip-gram Word2Vec modelling, to generate meaningful vector representations of words. It can be used for research, text analysis, or any task requiring understanding of word semantics.

## Features
- Parses Wikipedia articles into individual sentences.
- Preprocesses text: lowercasing, punctuation removal, tokenization, stop word removal, and lemmatization.
- Trains a Skip-gram Word2Vec model on a large corpus.
- Computes semantic similarity between word pairs, including handling out-of-vocabulary (OOV) words by averaging subword embeddings or finding similar words.
- Exports similarity scores to CSV for further analysis.
- Modular code structure for easy adaptation and experimentation.

## Requirements
- Python 3.8+
- Python libraries:
  - `numpy`
  - `pandas`
  - `gensim`
  - `nltk`
  - `scikit-learn`
  - `re`
  
**NLTK resources required**:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

## How It Works

1. **Corpus Processing**  
   - Reads the Wikipedia text file.  
   - Removes `<unk>` tokens.  
   - Applies text preprocessing:  
     - Lowercasing  
     - Punctuation removal  
     - Tokenization  
     - Stop word removal  
     - Lemmatization  

2. **Word2Vec Training**  
   - Trains a Skip-gram Word2Vec model on the processed corpus.  
   - Configurable parameters:  
     - Embedding dimension: 200  
     - Window size: 10  
     - Minimum word count: 5  

3. **Similarity Computation**  
   - Computes cosine similarity between vectors of word pairs.  

4. **OOV (Out-of-Vocabulary) Handling**  
   Words not present in the trained model are handled in **two ways**:  
   - **Subword Averaging**: Constructs a vector by averaging embeddings of known subword units.  
   - **Closest Known Word**: Finds the most similar known word in the vocabulary and uses its vector.  
