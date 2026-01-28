# FIRST: RENAME THIS FILE TO sentiment_utils.py 

# YOUR NAMES HERE:


"""

CS 4120
Homework 4
Fall 2025

Utility functions for HW 4, to be imported into the corresponding notebook(s).

Add any functions to this file that you think will be useful to you in multiple notebooks.
"""
# fancy data structures
from collections import defaultdict, Counter
# for tokenizing and precision, recall, f_measure, and accuracy functions
import nltk
from nltk.classify import NaiveBayesClassifier
# for plotting
import matplotlib.pyplot as plt
# so that we can indicate a function in a type hint
from typing import Callable
nltk.download('punkt')

def generate_tuples_from_file(training_file_path: str) -> list:
    """
    Generates data from file formated like:

    tokenized text from file: [[word1, word2, ...], [word1, word2, ...], ...]
    labels: [0, 1, 0, 1, ...]
    
    Parameters:
        training_file_path - str path to file to read in
    Return:
        a list of lists of tokens and a list of int labels
    """
    # PROVIDED
    f = open(training_file_path, "r", encoding="utf8")
    X = []
    y = []
    for review in f:
        if len(review.strip()) == 0:
            continue
        dataInReview = review.strip().split("\t")
        if len(dataInReview) != 3:
            continue
        else:
            t = tuple(dataInReview)
            if (not t[2] == '0') and (not t[2] == '1'):
                print("WARNING")
                continue
            X.append(nltk.word_tokenize(t[1]))
            y.append(int(t[2]))
    f.close()  
    return X, y


"""
NOTE: for all of the following functions, we have provided the function signature and docstring, *that we used*, as a guide.
You are welcome to implement these functions as they are, change their function signatures as needed, or not use them at all.
Make sure that you properly update any docstrings as needed.
"""


def get_prfa(dev_y: list, preds: list, verbose=False) -> tuple:
    """
    Calculate precision, recall, f1, and accuracy for a given set of predictions and labels.
    Args:
        dev_y: list of labels
        preds: list of predictions
        verbose: whether to print the metrics
    Returns:
        tuple of precision, recall, f1, and accuracy
    """
    #TODO: implement this function
    from nltk.metrics import precision, recall, f_measure
    
    reference_sets = defaultdict(set)
    test_sets = defaultdict(set)
    
    for i, (true, pred) in enumerate(zip(dev_y, preds)):
        reference_sets[true].add(i)
        test_sets[pred].add(i)
    
    prec = precision(reference_sets[1], test_sets[1])
    rec = recall(reference_sets[1], test_sets[1])
    f1 = f_measure(reference_sets[1], test_sets[1])

    correct = sum(1 for true, pred in zip(dev_y, preds) if true == pred)
    acc = correct / len(dev_y) if dev_y else 0
    
    return prec, rec, f1, acc

def create_training_graph(metrics_fun: Callable, train_feats: list, dev_feats: list, kind: str, savepath: str = None, verbose: bool = False) -> None:
    """
    Create a graph of the classifier's performance on the dev set as a function of the amount of training data.
    Args:
        metrics_fun: a function that takes in training data and dev data and returns a tuple of metrics
        train_feats: a list of training data in the format [(feats, label), ...]
        dev_feats: a list of dev data in the format [(feats, label), ...]
        kind: the kind of model being used (will go in the title)
        savepath: the path to save the graph to (if None, the graph will not be saved)
        verbose: whether to print the metrics
    """
    #TODO: implement this function
    train_sizes = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for size in train_sizes:
        n_samples = int(len(train_feats) * size)
        if n_samples == 0:
            continue
        
        train_subset = train_feats[:n_samples]

        if metrics_fun is None:
            classifier = NaiveBayesClassifier.train(train_subset)
            dev_y_true = [label for _, label in dev_feats]
            dev_predictions = [classifier.classify(feats) for feats, _ in dev_feats]
            p, r, f, a = get_prfa(dev_y_true, dev_predictions)
        else:
            p, r, f, a = metrics_fun(train_subset, dev_feats)
        
        precisions.append(p)
        recalls.append(r)
        f1_scores.append(f)
        accuracies.append(a)
    
    plt.figure(figsize=(10, 6))
    
    x_percentages = [int(s * 100) for s in train_sizes[:len(accuracies)]]
    
    plt.plot(x_percentages, precisions, 'b-o', label='Precision', linewidth=2, markersize=6)
    plt.plot(x_percentages, recalls, 'r-s', label='Recall', linewidth=2, markersize=6)
    plt.plot(x_percentages, f1_scores, 'g-^', label='F1 Score', linewidth=2, markersize=6)
    plt.plot(x_percentages, accuracies, 'm-d', label='Accuracy', linewidth=2, markersize=6)

    plt.xlabel('Percentage of Training Data (%)', fontsize=12)  
    plt.ylabel('Performance Score', fontsize=12)  
    plt.title(f'{kind}', fontsize=14, fontweight='bold')  
    plt.legend(loc='lower right', fontsize=10)  
    plt.grid(True, alpha=0.3, linestyle='--')  
    plt.ylim([0, 1.05])  
    plt.xticks(x_percentages) 

    plt.axhline(y=0.5, color='gray', linestyle=':', alpha=0.3, linewidth=1)
    
    plt.tight_layout()
    
    if savepath:
        plt.savefig(savepath, dpi=150, bbox_inches='tight') 
    plt.show()
    
    return {
        'train_percentages': x_percentages,
        'precision': precisions,
        'recall': recalls,
        'f1': f1_scores,
        'accuracy': accuracies
    }



def create_index(all_train_data_X: list) -> list:
    """
    Given the training data, create a list of all the words in the training data.
    Args:
        all_train_data_X: a list of all the training data in the format [[word1, word2, ...], ...]
    Returns:
        vocab: a list of all the unique words in the training data
    """
    # figure out what our vocab is and what words correspond to what indices
    #TODO: implement this function
    vocab = set()
    for document in all_train_data_X:
        vocab.update(document)
    return sorted(list(vocab))


def featurize(vocab: list, data_to_be_featurized_X: list, binary: bool = False, verbose: bool = False) -> list:
    """
    Create vectorized BoW representations of the given data.
    Args:
        vocab: a list of words in the vocabulary
        data_to_be_featurized_X: a list of data to be featurized in the format [[word1, word2, ...], ...]
        binary: whether or not to use binary features
        verbose: boolean for whether or not to print out progress
    Returns:
        a list of sparse vector representations of the data in the format [[count1, count2, ...], ...]
    """
    # using a Counter is essential to having this not take forever
    #TODO: implement this function
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    
    featurized_data = []
    
    for i, document in enumerate(data_to_be_featurized_X):
        
        features = [0] * len(vocab)
        
        if binary:
            for word in set(document): 
                if word in word_to_idx:
                    features[word_to_idx[word]] = 1
        else:
            word_counts = Counter(document)
            for word, count in word_counts.items():
                if word in word_to_idx:
                    features[word_to_idx[word]] = count
        
        featurized_data.append(features)
    
    return featurized_data