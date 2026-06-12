from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

def train_logistic_regression(X_train, y_train, random_state):
    #train Logistic Regression
    model = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def train_decision_tree(X_train, y_train, random_state):
    #train Decision Tree
    model = DecisionTreeClassifier(max_depth=10, random_state=random_state)
    model.fit(X_train, y_train)
    return model