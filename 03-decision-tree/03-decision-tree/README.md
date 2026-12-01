# Decision Tree Classification with Pruning

## Objective

Implement a Decision Tree classifier and analyze
the effect of pre-pruning on model complexity
and classification performance.

## Dataset

Scikit-learn Wine Dataset

- Total samples: 178
- Input features: 13
- Target classes: 3
- Training data: 70%
- Testing data: 30%

## Algorithm

A Decision Tree is a supervised machine learning
algorithm that makes predictions by splitting
data based on feature values.

## Pruning

Pruning controls the complexity of a Decision Tree
and can help reduce overfitting.

This experiment uses pre-pruning by restricting
the maximum tree depth to 3.

## Methodology

1. Load the Wine dataset.
2. Split the dataset into training and testing sets.
3. Train an unrestricted Decision Tree.
4. Evaluate classification performance.
5. Train a Decision Tree with maximum depth 3.
6. Compare accuracy and model complexity.
7. Visualize both Decision Trees.

## Experimental Results

| Metric | Before Pruning | After Pruning |
|---|---:|---:|
| Accuracy | 96.30% | 96.30% |
| Tree Depth | 4 | 3 |
| Leaf Nodes | 8 | 7 |

## Conclusion

Pre-pruning reduced tree depth and the number
of leaf nodes without reducing test accuracy.

The pruned model is simpler and easier to interpret.

## Limitations

- Only one dataset is evaluated.
- Only one pruning depth is tested.
- A single train-test split is used.
- Reduced overfitting is not established by this
  experiment alone.

## Future Improvements

- Experiment with different maximum depths.
- Apply cost-complexity post-pruning.
- Perform cross-validation.
- Compare training and testing accuracy.

## Technologies

- Python
- Scikit-learn
- Matplotlib

## Execution

pip install -r requirements.txt

python decision_tree.py
