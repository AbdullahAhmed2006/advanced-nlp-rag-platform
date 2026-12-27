# Classical NLP Baselines

Naive Bayes is a probabilistic classifier based on Bayes theorem with a strong independence assumption: it treats every word in a document as independent of the others given the class. Multinomial Naive Bayes estimates, for each class, the probability of each word appearing in that class, with Laplace smoothing for unseen words. Despite the unrealistic independence assumption, Naive Bayes text classification works surprisingly well, trains in milliseconds, and is the standard first baseline for sentiment analysis and spam filtering.

TF-IDF represents a document as a vector where each term is weighted by its frequency in the document multiplied by the inverse document frequency across the corpus. Common words get low weight and distinctive words get high weight. A feed-forward Artificial Neural Network, also called a multilayer perceptron or MLP, can classify TF-IDF vectors through hidden layers with nonlinear activations. The MLP learns feature interactions that Naive Bayes cannot, at the cost of more training data and compute.

Honest evaluation compares these baselines against sequence models like LSTM and Transformer models like BERT on the same held-out test set, reporting accuracy, precision, recall, and F1 score, plus a confusion matrix. A model that cannot beat Naive Bayes is not an improvement, no matter how advanced it sounds.
