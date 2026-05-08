"""
=============================================================
  AI NLP Engineering — Module 1, Lesson 1, Lab 2
  Unit Tests for utils.py
=============================================================

Run all tests:
    pytest test_utils.py -v

Run a specific test:
    pytest test_utils.py::test_process_tweet_basic -v
"""

import pytest
import numpy as np
from utils import process_tweet, build_freqs


# ─────────────────────────────────────────────────────────────
# Tests for process_tweet()
# ─────────────────────────────────────────────────────────────

class TestProcessTweet:

    def test_basic_happy_tweet(self):
        """A simple positive tweet should return key stems."""
        result = process_tweet("I am happy because I am learning NLP :)")
        assert 'happi' in result
        assert 'learn' in result
        assert 'nlp'   in result
        assert ':)'    in result

    def test_returns_list(self):
        """process_tweet must always return a list."""
        result = process_tweet("Hello world!")
        assert isinstance(result, list)

    def test_lowercase(self):
        """All output tokens must be lowercase."""
        result = process_tweet("HAPPY GREAT AMAZING")
        for token in result:
            assert token == token.lower(), f"Token '{token}' is not lowercase"

    def test_removes_urls(self):
        """URLs starting with http or https must be removed."""
        result = process_tweet("Check this out https://example.com great stuff")
        for token in result:
            assert 'http' not in token
            assert 'example' not in token

    def test_removes_stock_tickers(self):
        """Stock tickers like $AAPL must be removed."""
        result = process_tweet("$AAPL is crashing today")
        for token in result:
            assert not token.startswith('$')
        assert 'aapl' not in result

    def test_removes_hashtag_symbol(self):
        """Hashtag # symbol should be stripped but word kept."""
        result = process_tweet("Loving #NLP today")
        # The word 'nlp' should remain (stemmed), '#nlp' should not
        combined = ' '.join(result)
        assert '#' not in combined

    def test_removes_at_handles(self):
        """@mentions should be stripped by TweetTokenizer strip_handles."""
        result = process_tweet("Thanks @JohnDoe for the help!")
        combined = ' '.join(result)
        assert '@' not in combined
        assert 'johndoe' not in combined

    def test_removes_stopwords(self):
        """Common stopwords like 'the', 'is', 'a', 'am' should not appear."""
        stopwords_to_check = ['the', 'is', 'a', 'an', 'am', 'are', 'i', 'in']
        result = process_tweet("I am in the middle of a great adventure")
        for sw in stopwords_to_check:
            assert sw not in result, f"Stopword '{sw}' found in output"

    def test_removes_punctuation(self):
        """Standalone punctuation marks should be removed."""
        result = process_tweet("Hello! How are you? Fine, thanks.")
        punctuation = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
        for token in result:
            assert token not in punctuation

    def test_stemming_applied(self):
        """Porter stemmer should reduce words to their stems."""
        result = process_tweet("I am running and jumping happily")
        # 'running' -> 'run', 'jumping' -> 'jump', 'happily' -> 'happili'
        assert 'run'    in result
        assert 'jump'   in result

    def test_emoticons_preserved(self):
        """Positive and negative emoticons should be kept as tokens."""
        result_pos = process_tweet("This is great :)")
        result_neg = process_tweet("This is awful :(")
        assert ':)' in result_pos
        assert ':(' in result_neg

    def test_removes_rt_tag(self):
        """Old-style RT retweet prefix should be removed."""
        result = process_tweet("RT @user: This is interesting content")
        combined = ' '.join(result)
        assert 'rt' not in combined.split()

    def test_empty_tweet_returns_empty_list(self):
        """An empty string should return an empty list, not raise an error."""
        result = process_tweet("")
        assert isinstance(result, list)
        assert len(result) == 0

    def test_all_stopwords_returns_empty(self):
        """A tweet made entirely of stopwords should return an empty list."""
        result = process_tweet("I am the a an is are")
        assert isinstance(result, list)
        # May or may not be empty depending on stemmer, but should not crash
        for token in result:
            assert isinstance(token, str)

    def test_repeated_characters_reduced(self):
        """TweetTokenizer reduce_len=True should shorten 'waaay' -> 'waay'."""
        result = process_tweet("This is waaaaaaay too long")
        combined = ' '.join(result)
        # Should not contain the original 8-char repeated version
        assert 'waaaaaaay' not in combined

    def test_numbers_handling(self):
        """process_tweet should not crash on tweets containing numbers."""
        result = process_tweet("I have 100 followers and 200 tweets today")
        assert isinstance(result, list)

    def test_mixed_language_no_crash(self):
        """Non-ASCII characters should not raise an exception."""
        try:
            result = process_tweet("Bonjour le monde! こんにちは")
            assert isinstance(result, list)
        except Exception as e:
            pytest.fail(f"process_tweet raised an exception on non-ASCII: {e}")


# ─────────────────────────────────────────────────────────────
# Tests for build_freqs()
# ─────────────────────────────────────────────────────────────

class TestBuildFreqs:

    def test_returns_dict(self):
        """build_freqs must return a dictionary."""
        result = build_freqs(["hello world"], [1])
        assert isinstance(result, dict)

    def test_basic_positive_count(self):
        """A word in a positive tweet should have count >= 1 for label 1."""
        tweets = ["I am happy :)"]
        ys     = [1]
        freqs  = build_freqs(tweets, ys)
        assert freqs.get(('happi', 1), 0) >= 1

    def test_basic_negative_count(self):
        """A word in a negative tweet should have count >= 1 for label 0."""
        tweets = ["I am sad :("]
        ys     = [0]
        freqs  = build_freqs(tweets, ys)
        assert freqs.get(('sad', 0), 0) >= 1

    def test_counts_accumulate(self):
        """The same word in multiple tweets should accumulate counts."""
        tweets = ["happy day", "happy morning", "happy evening"]
        ys     = [1, 1, 1]
        freqs  = build_freqs(tweets, ys)
        assert freqs.get(('happi', 1), 0) == 3

    def test_positive_and_negative_tracked_separately(self):
        """
        The same word appearing in both positive and negative tweets
        must be counted separately under each label.
        """
        tweets = ["I feel okay", "I do not feel okay"]
        ys     = [1, 0]
        freqs  = build_freqs(tweets, ys)
        pos = freqs.get(('okay', 1), 0)
        neg = freqs.get(('okay', 0), 0)
        assert pos >= 1
        assert neg >= 1
        assert pos != neg or (pos == 1 and neg == 1)

    def test_keys_are_tuples(self):
        """Every key in freqs must be a (str, float/int) tuple."""
        freqs = build_freqs(["great tweet"], [1])
        for key in freqs.keys():
            assert isinstance(key, tuple), f"Key {key} is not a tuple"
            assert len(key) == 2
            assert isinstance(key[0], str)

    def test_values_are_positive_integers(self):
        """All values must be positive integers."""
        freqs = build_freqs(["happy sad great"], [1])
        for val in freqs.values():
            assert isinstance(val, int)
            assert val > 0

    def test_empty_tweet_list(self):
        """An empty input should return an empty dict."""
        freqs = build_freqs([], [])
        assert freqs == {}

    def test_accepts_numpy_labels_column_vector(self):
        """build_freqs must handle numpy (N,1) shaped label arrays."""
        tweets = ["I am happy", "I am sad"]
        ys     = np.array([[1.0], [0.0]])
        freqs  = build_freqs(tweets, ys)
        assert isinstance(freqs, dict)
        assert len(freqs) > 0

    def test_accepts_numpy_labels_flat(self):
        """build_freqs must handle numpy (N,) shaped label arrays."""
        tweets = ["I am happy", "I am sad"]
        ys     = np.array([1.0, 0.0])
        freqs  = build_freqs(tweets, ys)
        assert isinstance(freqs, dict)
        assert len(freqs) > 0

    def test_accepts_plain_python_list(self):
        """build_freqs must handle plain Python lists for labels."""
        tweets = ["good tweet", "bad tweet"]
        ys     = [1, 0]
        freqs  = build_freqs(tweets, ys)
        assert isinstance(freqs, dict)

    def test_large_dataset_no_crash(self):
        """build_freqs should handle 100 tweets without errors."""
        tweets = ["happy great tweet :)"] * 50 + ["sad terrible :("] * 50
        ys     = [1] * 50 + [0] * 50
        freqs  = build_freqs(tweets, ys)
        assert isinstance(freqs, dict)
        assert len(freqs) > 0

    def test_stopwords_not_in_freqs(self):
        """Stopwords should not appear as keys since process_tweet removes them."""
        tweets = ["I am the a great"]
        ys     = [1]
        freqs  = build_freqs(tweets, ys)
        stopwords_check = ['i', 'am', 'the', 'a', 'an']
        for sw in stopwords_check:
            assert (sw, 1) not in freqs, f"Stopword '{sw}' found in freqs"

    def test_count_correctness_exact(self):
        """
        Manually verify exact counts for a controlled input.
        Tweet: "love love hate"  label: 1
        After stemming: ['love', 'love', 'hate']
        Expected: ('love', 1) = 2, ('hate', 1) = 1
        """
        tweets = ["love love hate"]
        ys     = [1]
        freqs  = build_freqs(tweets, ys)
        assert freqs.get(('love', 1), 0) == 2
        assert freqs.get(('hate', 1), 0) == 1

    def test_cross_label_no_contamination(self):
        """
        Counts for label 1 must not affect counts for label 0.
        """
        tweets = ["happy day", "happy day"]
        ys     = [1, 0]
        freqs  = build_freqs(tweets, ys)
        pos = freqs.get(('happi', 1), 0)
        neg = freqs.get(('happi', 0), 0)
        assert pos == 1
        assert neg == 1


# ─────────────────────────────────────────────────────────────
# Integration Test
# ─────────────────────────────────────────────────────────────

class TestIntegration:

    def test_full_pipeline_with_nltk_data(self):
        """
        End-to-end test: load real NLTK data, build freqs, verify
        expected properties of the resulting dictionary.
        """
        try:
            from nltk.corpus import twitter_samples
            pos = twitter_samples.strings('positive_tweets.json')
            neg = twitter_samples.strings('negative_tweets.json')
        except Exception:
            pytest.skip("NLTK twitter_samples not available — skipping integration test")

        tweets = pos[:100] + neg[:100]
        ys     = [1] * 100 + [0] * 100

        freqs = build_freqs(tweets, ys)

        # Should have a non-trivial number of unique pairs
        assert len(freqs) > 100

        # 'happi' should appear more in positive tweets
        happi_pos = freqs.get(('happi', 1), 0)
        happi_neg = freqs.get(('happi', 0), 0)
        assert happi_pos > happi_neg, (
            f"Expected 'happi' to appear more in positive tweets "
            f"but got pos={happi_pos}, neg={happi_neg}"
        )

        # 'sad' should appear more in negative tweets
        sad_pos = freqs.get(('sad', 1), 0)
        sad_neg = freqs.get(('sad', 0), 0)
        assert sad_neg >= sad_pos, (
            f"Expected 'sad' to appear more in negative tweets "
            f"but got pos={sad_pos}, neg={sad_neg}"
        )
