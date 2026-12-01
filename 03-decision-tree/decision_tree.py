# Decision Tree Classification with Pruning

import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, accuracy_score

# Load Wine dataset
wine = load_wine()
X, y = wine.data, wine.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Decision Tree without pruning
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Evaluate before pruning
y_pred = clf.predict(X_test)
acc_before = accuracy_score(y_test, y_pred)

print("Before Pruning:")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", acc_before)
print("Tree Depth:", clf.get_depth())
print("Leaf Nodes:", clf.get_n_leaves())

# Decision Tree with pre-pruning
pruned_clf = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

pruned_clf.fit(X_train, y_train)

# Evaluate after pruning
y_pred_pruned = pruned_clf.predict(X_test)
acc_after = accuracy_score(y_test, y_pred_pruned)

print("\nAfter Pruning:")
print("Confusion Matrix:\n",
      confusion_matrix(y_test, y_pred_pruned))
print("Accuracy:", acc_after)
print("Tree Depth:", pruned_clf.get_depth())
print("Leaf Nodes:", pruned_clf.get_n_leaves())

# Visualize unpruned Decision Tree
plt.figure(figsize=(16, 10))
plot_tree(
    clf,
    feature_names=wine.feature_names,
    class_names=wine.target_names,
    filled=True
)
plt.title("Decision Tree Before Pruning")
plt.savefig("before_pruning.png", dpi=300)
plt.show()
plt.close()

# Visualize pruned Decision Tree
plt.figure(figsize=(16, 10))
plot_tree(
    pruned_clf,
    feature_names=wine.feature_names,
    class_names=wine.target_names,
    filled=True
)
plt.title("Decision Tree After Pre-Pruning")
plt.savefig("after_pruning.png", dpi=300)
plt.show()
plt.close()

# Accuracy comparison
plt.bar(
    ["Before Pruning", "After Pruning"],
    [acc_before * 100, acc_after * 100],
    color=["steelblue", "seagreen"]
)

plt.ylabel("Accuracy (%)")
plt.title("Decision Tree Performance Comparison")
plt.ylim(0, 105)
plt.savefig("accuracy_comparison.png", dpi=300)
plt.show()
