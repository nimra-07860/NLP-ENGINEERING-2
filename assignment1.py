"""
=============================================================
  AI NLP Engineering — Module 1, Lesson 1
  Assignment 1: Logistic Regression Tweet Sentiment Classifier
=============================================================

This is the assignment that Lab 2 builds toward.
It uses build_freqs() from utils.py to extract features,
then trains a logistic regression classifier from scratch
using gradient descent.

Run:
    python assignment1.py
"""

import numpy as np
import matplotlib.pyplot as plt
from nltk.corpus import twitter_samples

from utils import process_tweet, build_freqs


# ─────────────────────────────────────────────────────────────
# PART 1 — Logistic Regression Functions
# ─────────────────────────────────────────────────────────────

def sigmoid(z):
    """
    Compute the sigmoid (logistic) function.

    sigmoid(z) = 1 / (1 + e^(-z))

    Maps any real number to the range (0, 1), which we interpret
    as the probability that a tweet is positive.

    Args:
        z (float | np.ndarray): Input value or array.

    Returns:
        h (float | np.ndarray): Sigmoid output, same shape as z.

    Examples:
        sigmoid(0)    -> 0.5      (no signal either way)
        sigmoid(100)  -> ~1.0     (strongly positive)
        sigmoid(-100) -> ~0.0     (strongly negative)
    """
    h = 1 / (1 + np.exp(-z))
    return h


def gradientDescent(x, y, theta, alpha, num_iters):
    """
    Train logistic regression using batch gradient descent.

    Updates theta (weights) to minimise the binary cross-entropy
    loss function:

        J(θ) = -1/m * Σ [ y·log(h) + (1-y)·log(1-h) ]

    where h = sigmoid(X · θ)

    Gradient update rule:
        θ := θ - (α/m) · Xᵀ · (h - y)

    Args:
        x         (np.ndarray): Feature matrix, shape (m, n).
                                Each row = [1, pos_score, neg_score].
        y         (np.ndarray): Label column vector, shape (m, 1).
                                1 = positive, 0 = negative.
        theta     (np.ndarray): Initial weights, shape (n, 1).
                                Typically np.zeros((n, 1)).
        alpha     (float)     : Learning rate (e.g. 1e-9).
        num_iters (int)       : Number of gradient descent steps.

    Returns:
        J     (float)       : Final cost after training.
        theta (np.ndarray)  : Trained weights, shape (n, 1).
    """
    m = x.shape[0]   # number of training examples

    for i in range(num_iters):

        # 1. Compute predictions: z = X·θ, h = sigmoid(z)
        z = np.dot(x, theta)
        h = sigmoid(z)

        # 2. Compute cost (binary cross-entropy)
        #    Clip h to avoid log(0)
        h_clipped = np.clip(h, 1e-9, 1 - 1e-9)
        J = (-1 / m) * (np.dot(y.T, np.log(h_clipped)) +
                         np.dot((1 - y).T, np.log(1 - h_clipped)))
        J = float(np.squeeze(J))

        # 3. Compute gradient and update theta
        gradient = (1 / m) * np.dot(x.T, (h - y))
        theta    = theta - alpha * gradient

        # Print cost every 100 iterations
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Iteration {i+1:>5} / {num_iters}   cost = {J:.6f}")

    return J, theta


# ─────────────────────────────────────────────────────────────
# PART 2 — Feature Extraction
# ─────────────────────────────────────────────────────────────

def extract_features(tweet, freqs):
    """
    Convert a single tweet into a 3-element feature vector.

    Feature vector:
        x = [1,  sum_pos,  sum_neg]
             ^      ^          ^
            bias   sum of freqs[(word, 1.0)] for all words in tweet
                              sum of freqs[(word, 0.0)] for all words in tweet

    Args:
        tweet (str)  : A raw tweet string.
        freqs (dict) : Frequency dictionary from build_freqs().

    Returns:
        x (np.ndarray): Feature vector of shape (1, 3).

    Example:
        >>> x = extract_features("I am happy :)", freqs)
        >>> x.shape
        (1, 3)
        >>> x
        array([[1., 437., 111.]])
    """
    word_l = process_tweet(tweet)
    x = np.zeros((1, 3))
    x[0, 0] = 1  # bias term

    for word in word_l:
        x[0, 1] += freqs.get((word, 1.0), 0)   # positive freq
        x[0, 2] += freqs.get((word, 0.0), 0)   # negative freq

    return x


# ─────────────────────────────────────────────────────────────
# PART 3 — Prediction and Accuracy
# ─────────────────────────────────────────────────────────────

def predict_tweet(tweet, freqs, theta):
    """
    Predict the sentiment of a single tweet.

    Args:
        tweet (str)         : Raw tweet string.
        freqs (dict)        : Frequency dictionary from build_freqs().
        theta (np.ndarray)  : Trained weights, shape (3, 1).

    Returns:
        y_pred (float): Probability that the tweet is positive.
                        > 0.5 → positive, ≤ 0.5 → negative.
    """
    x      = extract_features(tweet, freqs)
    y_pred = sigmoid(np.dot(x, theta))
    return float(np.squeeze(y_pred))


def test_logistic_regression(test_x, test_y, freqs, theta):
    """
    Evaluate classifier accuracy on a test set.

    Args:
        test_x (list[str])  : List of raw tweet strings.
        test_y (np.ndarray) : True labels, shape (m, 1).
        freqs  (dict)       : Frequency dictionary from build_freqs().
        theta  (np.ndarray) : Trained weights, shape (3, 1).

    Returns:
        accuracy (float): Fraction of correctly classified tweets.
    """
    y_hat = []

    for tweet in test_x:
        y_pred = predict_tweet(tweet, freqs, theta)
        y_hat.append(1.0 if y_pred > 0.5 else 0.0)

    y_hat  = np.array(y_hat).reshape(-1, 1)
    labels = test_y.reshape(-1, 1)

    accuracy = float(np.sum(y_hat == labels) / len(labels))
    return accuracy


# ─────────────────────────────────────────────────────────────
# PART 4 — Full Training Pipeline
# ─────────────────────────────────────────────────────────────

def main():

    # ── 4.1 Load Data ─────────────────────────────────────────
    print("=" * 60)
    print("STEP 1: Loading data")
    print("=" * 60)

    all_positive_tweets = twitter_samples.strings('positive_tweets.json')
    all_negative_tweets = twitter_samples.strings('negative_tweets.json')

    print(f"Positive tweets : {len(all_positive_tweets)}")
    print(f"Negative tweets : {len(all_negative_tweets)}")

    # ── 4.2 Train / Test Split (80/20) ────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Train / Test Split  (80% train, 20% test)")
    print("=" * 60)

    split = int(len(all_positive_tweets) * 0.8)   # 4000

    train_pos = all_positive_tweets[:split]
    train_neg = all_negative_tweets[:split]
    test_pos  = all_positive_tweets[split:]
    test_neg  = all_negative_tweets[split:]

    train_x = train_pos + train_neg   # 8000 tweets
    test_x  = test_pos  + test_neg    # 2000 tweets

    train_y = np.append(
        np.ones((len(train_pos), 1)),
        np.zeros((len(train_neg), 1)),
        axis=0
    )
    test_y = np.append(
        np.ones((len(test_pos), 1)),
        np.zeros((len(test_neg), 1)),
        axis=0
    )

    print(f"Training set  : {len(train_x)} tweets  labels shape: {train_y.shape}")
    print(f"Test set      : {len(test_x)}  tweets  labels shape: {test_y.shape}")

    # ── 4.3 Build Frequency Dictionary ────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Building frequency dictionary")
    print("=" * 60)

    freqs = build_freqs(train_x, train_y)
    print(f"Total (word, label) pairs : {len(freqs):,}")

    # ── 4.4 Build Feature Matrix ───────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Extracting features")
    print("=" * 60)

    # Stack feature vectors for all training tweets
    # X shape: (8000, 3)  — each row = [1, pos_score, neg_score]
    X = np.zeros((len(train_x), 3))
    for i, tweet in enumerate(train_x):
        X[i, :] = extract_features(tweet, freqs)

    Y = train_y   # shape (8000, 1)

    print(f"Feature matrix X shape : {X.shape}")
    print(f"Label vector   Y shape : {Y.shape}")
    print(f"\nFirst 5 feature vectors:")
    print(f"  {'bias':>6}  {'pos_score':>12}  {'neg_score':>12}  {'label':>7}")
    print("  " + "-" * 44)
    for i in range(5):
        print(f"  {X[i,0]:>6.0f}  {X[i,1]:>12.0f}  {X[i,2]:>12.0f}  {Y[i,0]:>7.0f}")

    # ── 4.5 Train Logistic Regression ─────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: Training logistic regression")
    print("=" * 60)

    # Hyperparameters
    alpha     = 1e-9    # learning rate
    num_iters = 1500    # gradient descent steps
    theta     = np.zeros((3, 1))   # initial weights [w_bias, w_pos, w_neg]

    print(f"Learning rate : {alpha}")
    print(f"Iterations    : {num_iters}")
    print(f"Initial theta : {theta.flatten()}\n")

    J, theta = gradientDescent(X, Y, theta, alpha, num_iters)

    print(f"\nFinal cost  : {J:.6f}")
    print(f"Final theta : {theta.flatten()}")

    # ── 4.6 Evaluate on Test Set ───────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 6: Evaluating on test set")
    print("=" * 60)

    # Training accuracy
    train_acc = test_logistic_regression(train_x, train_y, freqs, theta)
    print(f"Training accuracy : {train_acc * 100:.2f}%")

    # Test accuracy
    test_acc = test_logistic_regression(test_x, test_y, freqs, theta)
    print(f"Test accuracy     : {test_acc * 100:.2f}%")

    # ── 4.7 Inspect Misclassified Tweets ──────────────────────
    print("\n" + "=" * 60)
    print("STEP 7: Misclassified tweets")
    print("=" * 60)

    misclassified = []
    for tweet, label in zip(test_x, test_y.flatten()):
        y_pred = predict_tweet(tweet, freqs, theta)
        predicted = 1.0 if y_pred > 0.5 else 0.0
        if predicted != label:
            misclassified.append({
                'tweet'    : tweet,
                'label'    : int(label),
                'predicted': int(predicted),
                'prob'     : y_pred
            })

    print(f"Total misclassified : {len(misclassified)} / {len(test_x)}")

    if misclassified:
        print("\nFirst 5 misclassified examples:")
        print("-" * 60)
        for item in misclassified[:5]:
            true_str = 'positive' if item['label'] == 1 else 'negative'
            pred_str = 'positive' if item['predicted'] == 1 else 'negative'
            print(f"Tweet     : {item['tweet'][:80]}")
            print(f"True label: {true_str}   Predicted: {pred_str}   "
                  f"Prob: {item['prob']:.4f}")
            print()

    # ── 4.8 Predict on Custom Tweets ──────────────────────────
    print("=" * 60)
    print("STEP 8: Predict on custom tweets")
    print("=" * 60)

    my_tweets = [
        "I am happy today :)",
        "I am sad and disappointed :(",
        "This is great news!",
        "Terrible experience, never again",
        "The weather is okay I guess",
        "I love learning NLP, it's fascinating!",
        "Nothing is working and I hate this",
        "@mynewhandle is the worst",
    ]

    print(f"\n  {'Tweet':<50} {'Prob':>7}  {'Prediction'}")
    print("  " + "-" * 72)
    for tweet in my_tweets:
        prob = predict_tweet(tweet, freqs, theta)
        label = 'POSITIVE :)' if prob > 0.5 else 'NEGATIVE :('
        print(f"  {tweet[:50]:<50} {prob:>7.4f}  {label}")

    # ── 4.9 Visualize Decision Boundary ───────────────────────
    print("\n" + "=" * 60)
    print("STEP 9: Plotting")
    print("=" * 60)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Assignment 1 — Logistic Regression Sentiment Classifier",
                 fontsize=13, fontweight='bold')

    # Plot A: Feature space scatter (pos_score vs neg_score)
    ax = axes[0]

    # Build test feature matrix
    X_test = np.zeros((len(test_x), 3))
    for i, tweet in enumerate(test_x):
        X_test[i, :] = extract_features(tweet, freqs)

    pos_idx = test_y.flatten() == 1
    neg_idx = test_y.flatten() == 0

    ax.scatter(X_test[pos_idx, 1], X_test[pos_idx, 2],
               color='#639922', alpha=0.4, s=10, label='positive')
    ax.scatter(X_test[neg_idx, 1], X_test[neg_idx, 2],
               color='#E24B4A', alpha=0.4, s=10, label='negative')

    # Decision boundary: theta[0] + theta[1]*x1 + theta[2]*x2 = 0
    # => x2 = -(theta[0] + theta[1]*x1) / theta[2]
    x1_range = np.linspace(0, X_test[:, 1].max(), 200)
    if theta[2] != 0:
        x2_boundary = -(theta[0] + theta[1] * x1_range) / theta[2]
        ax.plot(x1_range, x2_boundary, 'k--', linewidth=1.2,
                label='decision boundary')

    ax.set_xlabel('Positive score  (sum of pos freq)', fontsize=10)
    ax.set_ylabel('Negative score  (sum of neg freq)', fontsize=10)
    ax.set_title('Feature space — test set', fontsize=10)
    ax.legend(fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # Plot B: Predicted probability histogram
    ax2 = axes[1]
    probs_pos = [predict_tweet(t, freqs, theta) for t in test_pos]
    probs_neg = [predict_tweet(t, freqs, theta) for t in test_neg]

    ax2.hist(probs_pos, bins=40, color='#639922', alpha=0.6,
             label='positive tweets', density=True)
    ax2.hist(probs_neg, bins=40, color='#E24B4A', alpha=0.6,
             label='negative tweets', density=True)
    ax2.axvline(0.5, color='black', linestyle='--', linewidth=1,
                label='decision threshold (0.5)')
    ax2.set_xlabel('Predicted probability (positive)', fontsize=10)
    ax2.set_ylabel('Density', fontsize=10)
    ax2.set_title('Predicted probability distribution', fontsize=10)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('assignment1_results.png', dpi=150, bbox_inches='tight')
    print("Saved: assignment1_results.png")
    plt.show()

    print("\n" + "=" * 60)
    print("Assignment 1 complete.")
    print(f"Final test accuracy: {test_acc * 100:.2f}%")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    main()
