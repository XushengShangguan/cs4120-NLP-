from collections import Counter
import numpy as np
import math

"""
CS 4120, Fall 2025
Homework 3 - starter code
"""

# constants
SENTENCE_BEGIN = "<s>"
SENTENCE_END = "</s>"
UNK = "<UNK>"


# UTILITY FUNCTIONS

def create_ngrams(tokens: list, n: int) -> list:
  """Creates n-grams for the given token sequence.
  Args:
    tokens (list): a list of tokens as strings
    n (int): the length of n-grams to create

  Returns:
    list: list of tuples of strings, each tuple being one of the individual n-grams
  """
  # STUDENTS IMPLEMENT 
  ngrams = []
  for i in range(len(tokens) - n + 1):
    ngram = tuple(tokens[i:i+n])
    ngrams.append(ngram)
  return ngrams

def read_file(path: str) -> list:
  """
  Reads the contents of a file in line by line.
  Args:
    path (str): the location of the file to read

  Returns:
    list: list of strings, the contents of the file
  """
  # PROVIDED
  f = open(path, "r", encoding="utf-8")
  contents = f.readlines()
  f.close()
  return contents

def tokenize_line(line: str, ngram: int, 
                   by_char: bool = True, 
                   sentence_begin: str=SENTENCE_BEGIN, 
                   sentence_end: str=SENTENCE_END):
  """
  Tokenize a single string. Glue on the appropriate number of 
  sentence begin tokens and sentence end tokens (ngram - 1), except
  for the case when ngram == 1, when there will be one sentence begin
  and one sentence end token.
  Args:
    line (str): text to tokenize
    ngram (int): ngram preparation number
    by_char (bool): default value True, if True, tokenize by character, if
      False, tokenize by whitespace
    sentence_begin (str): sentence begin token value
    sentence_end (str): sentence end token value

  Returns:
    list of strings - a single line tokenized
  """
  # PROVIDED
  inner_pieces = None
  if by_char:
    inner_pieces = list(line)
  else:
    # otherwise split on white space
    inner_pieces = line.split()

  if ngram == 1:
    tokens = [sentence_begin] + inner_pieces + [sentence_end]
  else:
    tokens = ([sentence_begin] * (ngram - 1)) + inner_pieces + ([sentence_end] * (ngram - 1))
  # always count the unigrams
  return tokens


def tokenize(data: list, ngram: int, 
                   by_char: bool = True, 
                   sentence_begin: str=SENTENCE_BEGIN, 
                   sentence_end: str=SENTENCE_END):
  """
  Tokenize each line in a list of strings. Glue on the appropriate number of 
  sentence begin tokens and sentence end tokens (ngram - 1), except
  for the case when ngram == 1, when there will be one sentence begin
  and one sentence end token.
  Args:
    data (list): list of strings to tokenize
    ngram (int): ngram preparation number
    by_char (bool): default value True, if True, tokenize by character, if
      False, tokenize by whitespace
    sentence_begin (str): sentence begin token value
    sentence_end (str): sentence end token value

  Returns:
    list of strings - all lines tokenized as one large list
  """
  # PROVIDED
  total = []
  # also glue on sentence begin and end items
  for line in data:
    line = line.strip()
    # skip empty lines
    if len(line) == 0:
      continue
    tokens = tokenize_line(line, ngram, by_char, sentence_begin, sentence_end)
    total += tokens
  return total


class LanguageModel:

  def __init__(self, n_gram):
    """Initializes an untrained LanguageModel
    Args:
      n_gram (int): the n-gram order of the language model to create
    """
    # STUDENTS IMPLEMENT
    self.ngram = n_gram
    self.vocab = set()
    self.ngram_counts = Counter()
    self.n_minus_1_counts = Counter()
  
  def train(self, tokens: list, verbose: bool = False) -> None:
    """Trains the language model on the given tokenized data. This method processes training data through several key steps:
        1. Identifies and replaces rare tokens with <UNK>
        2. Builds vocabulary from the processed tokens
        3. Counts all n-grams and (n-1)-grams for probability calculations
        4. Prepares internal data structures for scoring and generation
        
        Args:
            tokens (list): A flat list of all tokens from training data
                          Format: ['<s>', 'word1', 'word2', '</s>', '<s>', 'word3', '</s>', ...]
                          Each sentence is bracketed with <s> and </s> tokens
            verbose (bool): If True, prints detailed training statistics
        
        Processing Steps:
            Step 1: Count all tokens and identify rare ones (count = 1)
            Step 2: Replace rare tokens with <UNK> to handle unknown words at test time
            Step 3: Build final vocabulary (only tokens that appear 2+ times, plus <UNK>)
            Step 4: Create and count all n-grams from the processed token sequence
            Step 5: For n > 1, also count (n-1)-grams needed for conditional probabilities
        
       
    
    """
    # STUDENTS IMPLEMENT
    # count all tokens
    token_counts = Counter(tokens)
    rare_tokens = set()
    
    # replacement of rare tokens
    for token, count in token_counts.items():
      if count == 1 and token != SENTENCE_BEGIN and token != SENTENCE_END:
        rare_tokens.add(token)
    
    processed_tokens = []
    for token in tokens:
      if token in rare_tokens:
        processed_tokens.append(UNK)
      else:
        processed_tokens.append(token)
    
    # build vocab
    self.vocab = set(processed_tokens)
    all_ngrams = create_ngrams(processed_tokens, self.ngram)
    self.ngram_counts = Counter(all_ngrams)
    
    # count (n-1)-grams if n > 1
    if self.ngram > 1:
      all_n_minus_1_grams = create_ngrams(processed_tokens, self.ngram - 1)
      self.n_minus_1_counts = Counter(all_n_minus_1_grams)
     

  def score(self, sentence_tokens: list) -> float:
    """Calculates the probability score for a given string representing a single sequence of tokens. Uses the trained n-gram model to compute the probability of a sentence by multiplying the conditional probabilities of each n-gram in the sequence.
        
        Args:
            sentence_tokens (list): tokenized sequence to score (should include <s> and </s>)
                                   Example: ['<s>', 'hello', 'world', '</s>']
        
        Returns:
            float: the probability value of the sequence (NOT log probability)
                   This is the actual probability P(sentence), which can be very small
        
    Args:
      sentence_tokens (list): a tokenized sequence to be scored by this model
      
    Returns:
      float: the probability value of the given tokens for this model
    """
    # STUDENTS IMPLEMENT
    # replacing unknown words with <UNK>
    # Use copliot to help me with tokens for debug reason
    processed_tokens = []
    for token in sentence_tokens:
        if token in self.vocab:
            processed_tokens.append(token)
        else:
            processed_tokens.append(UNK)
    
    ngrams = create_ngrams(processed_tokens, self.ngram)
    size = len(self.vocab)
    prob = 1.0
    
    # calculate probability
    if self.ngram == 1:
      for ngram in ngrams:
        count = self.ngram_counts[ngram]
        prob *= (count + 1) / (sum(self.ngram_counts.values()) + size)
      return prob
    else:
      for ngram in ngrams:
        count = self.ngram_counts[ngram]
        prefix = ngram[:-1]
        prefix_count = self.n_minus_1_counts[prefix]
        prob *= (count + 1) / (prefix_count + size)
      return prob
    
  def generate_sentence(self) -> list:
    """Generates a single sentence from a trained language model using the Shannon technique.
    Shannon Technique:
            Instead of always picking the most probable word (which would be deterministic),
            we sample according to the learned probability distribution. This produces
            varied, natural-sounding sentences that reflect the statistical patterns
            in the training data.
      
    Returns:
      list: the generated sentence as a list of tokens
    """
    # STUDENTS IMPLEMENT
    # ugram = 1
    if self.ngram == 1:
      # create population and weights
      population = []
      for token in self.ngram_counts.keys():
        if token[0] != SENTENCE_BEGIN:
          population.append(token[0])
      
      weights = []
      for token in self.ngram_counts.keys():
        if token[0] != SENTENCE_BEGIN:
          weights.append(self.ngram_counts[token])
      
      # normalization    
      total_weight = sum(weights)
      probabilities = [w / total_weight for w in weights]
      
      # generate sentence
      sentence = []
      while True:
        next_word = np.random.choice(population, p=probabilities)
        if next_word == SENTENCE_END:
          break 
        sentence.append(next_word)
      return sentence
    
    # ngram > 1, the overall idea is similar to ugram = 1
    context = tuple([SENTENCE_BEGIN] * (self.ngram - 1))
    sentence = [] 

    while True:
      following = [] 
      counts = []     

      for ngram, count in self.ngram_counts.items():
        if ngram[:-1] == context:
          following.append(ngram[-1]) 
          counts.append(count)

      total_count = sum(counts)
      probabilities = [c / total_count for c in counts]

      next_word = np.random.choice(following, p=probabilities)
      
      if next_word == SENTENCE_END:
        break
      
      sentence.append(next_word)
      context = context[1:] + (next_word,)
      
    return sentence

  def generate(self, n: int) -> list:
    """Generates n sentences from a trained language model using the Shannon technique.
    Args:
      n (int): the number of sentences to generate
      
    Returns:
      list: a list containing lists of strings, one per generated sentence
    """
    # PROVIDED
    return [self.generate_sentence() for i in range(n)]


  def perplexity(self, sequence: list) -> float:
    """Calculates the perplexity score for a given sequence of tokens.
    Perplexity measures how well the model predicts the test sequence. Lower perplexity indicates better performance (model is less "perplexed").
    Args:
      sequence (list): a tokenized sequence to be evaluated for perplexity by this model
      
    Returns:
      float: the perplexity value of the given sequence for this model
    """
    # STUDENTS IMPLEMENT
    # replacing unknown words with <UNK>
    num_tokens = len(sequence)

    ngrams_in_sequence = create_ngrams(sequence, self.ngram)
    
    total_log_prob = 0.0

    vocab_size = len(self.vocab)
    
    # calculate perplexity when ngram = 1
    if self.ngram == 1:
      total_token_count = sum(self.ngram_counts.values())
      for unigram in ngrams_in_sequence:
        unigram_count = self.ngram_counts[unigram]
        prob = (unigram_count + 1) / (total_token_count + vocab_size)
        total_log_prob += math.log(prob, 2) 
      return math.pow(2, -total_log_prob / num_tokens)
    
    # calculate perplexity when ngram > 1
    for ngram in ngrams_in_sequence:
      context = ngram[:-1]
      ngram_count = self.ngram_counts[ngram]
      context_count = self.n_minus_1_counts[context]
      conditional_prob = (ngram_count + 1) / (context_count + vocab_size)
      total_log_prob += math.log(conditional_prob, 2)

    perplexity_score = math.pow(2, -total_log_prob / num_tokens)
    
    return perplexity_score
  
# not required
if __name__ == '__main__':
  print("if having a main is helpful to you, do whatever you want here, but please don't produce too much output :)")