# Design notes

ClassForge implements binary logistic regression directly with Python's standard library.
Numeric features are standardized using the training rows, then a batch gradient descent
loop minimizes log loss with optional L2 regularization. The model stores the feature
order, class order, scaling values, weights, and intercept so prediction is reproducible.

The second class in sorted order is the positive class for probability and metric reporting.
The CLI can train, evaluate on a labeled CSV, and predict from an unlabeled CSV. Evaluation
reports accuracy, precision, recall, F1, and positive-class counts.
