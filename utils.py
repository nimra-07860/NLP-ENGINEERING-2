import re
import string
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer


def process_tweet(tweet):
    """
    Process a raw tweet string into a list of clean word stems.

    Steps:
        1. Remove stock market tickers  (e.g. $GE)
        2. Remove old-style retweet tag (RT)
        3. Remove hyperlinks
        4. Remove hashtag symbol        (keep the word)
        5. Tokenize with TweetTokenizer (handles emoticons correctly)
        6. Remove English stopwords and punctuation
        7. Apply Porter stemming        (e.g. 'running' -> 'run')

    Args:
        tweet (str): A raw tweet string.

    Returns:
        tweets_clean (list[str]): List of processed word stems.

    Example:
        >>> process_tweet("I am happy because I am learning NLP :)")
        ['happi', 'learn', 'nlp', ':)']
    """
    stemmer = PorterStemmer()
    stopwords_english = stopwords.words('english')

    # 1. Remove stock market tickers like $GE
    tweet = re.sub(r'\$\w*', '', tweet)

    # 2. Remove old style retweet text "RT"
    tweet = re.sub(r'^RT[\s]+', '', tweet)

    # 3. Remove hyperlinks
    tweet = re.sub(r'https?:\/\/.*[\r\n]*', '', tweet)

    # 4. Remove hashtag symbol (keep the word itself)
    tweet = re.sub(r'#', '', tweet)

    # 5. Tokenize
    #    preserve_case=False : lowercase everything
    #    strip_handles=True  : remove @mentions
    #    reduce_len=True     : shorten repeated chars (e.g. 'waaay' -> 'waay')
    tokenizer = TweetTokenizer(
        preserve_case=False,
        strip_handles=True,
        reduce_len=True
    )
    tweet_tokens = tokenizer.tokenize(tweet)

    # 6. Remove stopwords and punctuation, then 7. stem
    tweets_clean = []
    for word in tweet_tokens:
        if (word not in stopwords_english and   # skip stopwords
                word not in string.punctuation):  # skip punctuation
            stem_word = stemmer.stem(word)        # apply stemming
            tweets_clean.append(stem_word)

    return tweets_clean


def build_freqs(tweets, ys):
    """
    Build a frequency dictionary mapping (word, label) pairs to counts.

    Iterates over every tweet, processes it into clean tokens via
    process_tweet(), and counts how many times each token appears
    alongside each sentiment label.

    The resulting dictionary is the core data structure used for
    feature extraction in the logistic regression assignment.

    Args:
        tweets (list[str])          : List of raw tweet strings.
        ys     (list | np.ndarray)  : Corresponding sentiment labels.
                                      1 = positive, 0 = negative.
                                      Accepts shape (N,) or (N, 1).

    Returns:
        freqs (dict): Dictionary where:
                        key   -> (word, label) tuple
                        value -> integer count of occurrences

    Example:
        >>> tweets = ["I am happy :)", "I am sad :("]
        >>> ys     = [1, 0]
        >>> freqs  = build_freqs(tweets, ys)
        >>> freqs[('happi', 1)]
        1
        >>> freqs[('sad', 0)]
        1

    How it works (pseudocode):
        freqs = {}
        for (label, tweet) in zip(ys, tweets):
            for word in process_tweet(tweet):
                pair = (word, label)
                freqs[pair] = freqs.get(pair, 0) + 1
        return freqs
    """
    # Flatten numpy arrays like (N, 1) -> [v1, v2, ...]
    if isinstance(ys, np.ndarray):
        yslist = np.squeeze(ys).tolist()
    else:
        yslist = ys

    freqs = {}

    for y, tweet in zip(yslist, tweets):
        for word in process_tweet(tweet):
            pair = (word, y)
            # If pair already exists, increment; otherwise start at 1
            freqs[pair] = freqs.get(pair, 0) + 1

    return freqs
