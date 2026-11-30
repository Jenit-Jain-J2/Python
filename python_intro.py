"""
PYTHON MANUAL FOR MACHINE LEARNING
===================================
A comprehensive, executable reference covering:
- Core Python syntax, data structures, control flow, functions, OOP
- Error handling, file I/O, and debugging
- Essential ML libraries: NumPy, Pandas, Matplotlib, Scikit-learn, TensorFlow, PyTorch
- Common bugs, reasons, and solutions in ML workflows
- Recommended project structure and best practices

Author: AI Assistant
Version: 1.0
Run: python python_ml_manual.py
"""

# =============================================================================
# SECTION 1: PYTHON BASICS — COMMANDS, RESULTS, AND COMMENTS
# =============================================================================

# ---------------------------------------------------------
# 1.1 Variables and Data Types
# ---------------------------------------------------------
# Python is dynamically typed. Common types: int, float, str, bool, None.

age = 25                # int
price = 19.99           # float
name = "Alice"          # str
is_student = True       # bool
nothing = None          # NoneType

print("--- 1.1 Data Types ---")
print(type(age))        # Expected: <class 'int'>
print(type(price))      # Expected: <class 'float'>
print(type(name))       # Expected: <class 'str'>
print(type(is_student)) # Expected: <class 'bool'>

# ---------------------------------------------------------
# 1.2 Strings and Formatting
# ---------------------------------------------------------
# F-strings are the preferred way to format strings (Python 3.6+).

greeting = f"Hello, {name}. You are {age} years old."
print("\n--- 1.2 Strings ---")
print(greeting)                     # Hello, Alice. You are 25 years old.
print(name.upper())                 # ALICE
print(name.lower())                 # alice
print(name.replace("Alice", "Bob")) # Bob

# ---------------------------------------------------------
# 1.3 Arithmetic and Operators
# ---------------------------------------------------------
a, b = 10, 3
print("\n--- 1.3 Operators ---")
print(a + b)    # 13
print(a - b)    # 7
print(a * b)    # 30
print(a / b)    # 3.3333333333333335
print(a // b)   # 3  (floor division)
print(a % b)    # 1  (modulus)
print(a ** b)   # 1000 (exponentiation)

# =============================================================================
# SECTION 2: DATA STRUCTURES
# =============================================================================

# ---------------------------------------------------------
# 2.1 Lists (mutable, ordered)
# ---------------------------------------------------------
fruits = ["apple", "banana", "cherry"]
fruits.append("orange")
fruits[0] = "mango"
print("\n--- 2.1 Lists ---")
print(fruits)            # ['mango', 'banana', 'cherry', 'orange']
print(fruits[1:3])       # ['banana', 'cherry']  (slicing)
print(len(fruits))       # 4

# ---------------------------------------------------------
# 2.2 Tuples (immutable, ordered)
# ---------------------------------------------------------
coordinates = (10.0, 20.0)
# coordinates[0] = 5  # This would raise a TypeError
print("\n--- 2.2 Tuples ---")
print(coordinates)       # (10.0, 20.0)

# ---------------------------------------------------------
# 2.3 Dictionaries (key-value pairs)
# ---------------------------------------------------------
person = {"name": "Alice", "age": 30, "city": "New York"}
person["email"] = "alice@example.com"
print("\n--- 2.3 Dictionaries ---")
print(person["name"])    # Alice
print(person.keys())     # dict_keys(['name', 'age', 'city', 'email'])
print(person.get("phone", "N/A")) # N/A (safe access)

# ---------------------------------------------------------
# 2.4 Sets (unordered, unique elements)
# ---------------------------------------------------------
unique_numbers = {1, 2, 3, 3, 4}
print("\n--- 2.4 Sets ---")
print(unique_numbers)    # {1, 2, 3, 4}

# =============================================================================
# SECTION 3: CONTROL FLOW
# =============================================================================

# ---------------------------------------------------------
# 3.1 Conditional Statements
# ---------------------------------------------------------
score = 85
print("\n--- 3.1 Conditionals ---")
if score >= 90:
    print("Grade: A")
elif score >= 80:
    print("Grade: B")   # This will be printed
else:
    print("Grade: C or below")

# ---------------------------------------------------------
# 3.2 Loops
# ---------------------------------------------------------
print("\n--- 3.2 Loops ---")
# For loop
for i in range(3):
    print(f"Iteration {i}")

# While loop
count = 0
while count < 2:
    print(f"While count: {count}")
    count += 1

# List comprehension (concise loop)
squares = [x**2 for x in range(5)]
print("Squares:", squares)  # [0, 1, 4, 9, 16]

# =============================================================================
# SECTION 4: FUNCTIONS AND MODULES
# =============================================================================

# ---------------------------------------------------------
# 4.1 Defining Functions
# ---------------------------------------------------------
def greet(name, greeting="Hello"):
    """Return a formatted greeting string."""
    return f"{greeting}, {name}!"

print("\n--- 4.1 Functions ---")
print(greet("Alice"))            # Hello, Alice!
print(greet("Bob", "Hi"))        # Hi, Bob!

# ---------------------------------------------------------
# 4.2 Lambda Functions (anonymous)
# ---------------------------------------------------------
square = lambda x: x ** 2
print("Lambda square of 5:", square(5))  # 25

# ---------------------------------------------------------
# 4.3 Importing Modules
# ---------------------------------------------------------
import math
print("Square root of 16:", math.sqrt(16))  # 4.0

# =============================================================================
# SECTION 5: OBJECT-ORIENTED PROGRAMMING (OOP)
# =============================================================================

# ---------------------------------------------------------
# 5.1 Classes and Objects
# ---------------------------------------------------------
class Model:
    """A simple machine learning model placeholder."""

    def __init__(self, name, learning_rate=0.01):
        self.name = name
        self.learning_rate = learning_rate
        self.is_trained = False

    def train(self, X, y):
        """Simulate training."""
        self.is_trained = True
        print(f"{self.name} trained with lr={self.learning_rate}")

    def predict(self, X):
        """Simulate prediction."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction.")
        return [0] * len(X)

print("\n--- 5.1 OOP ---")
my_model = Model("LinearRegression", learning_rate=0.1)
my_model.train([[1], [2]], [3, 4])
print(my_model.predict([[5]]))  # [0]

# =============================================================================
# SECTION 6: ERROR HANDLING — COMMON ERRORS, REASONS, AND SOLUTIONS
# =============================================================================

# ---------------------------------------------------------
# 6.1 Try-Except Block
# ---------------------------------------------------------
print("\n--- 6.1 Error Handling ---")
try:
    result = 10 / 0
except ZeroDivisionError as e:
    print(f"Caught an error: {e}")  # division by zero
finally:
    print("Execution continues after error handling.")

# ---------------------------------------------------------
# 6.2 Common Python Errors in ML Workflows
# ---------------------------------------------------------
"""
ERROR 1: TypeError — Unsupported operand type(s)
    Reason: Mixing incompatible types (e.g., string + integer).
    Solution: Convert types explicitly (int(), float(), str()).
    Example:
        # 1 + "2"  -> TypeError
        # int(1) + int("2") -> 3

ERROR 2: ValueError — could not convert string to float
    Reason: Data contains non-numeric characters (e.g., "N/A", "?").
    Solution: Use pd.to_numeric(..., errors='coerce') to convert invalid
             entries to NaN, then impute or drop.

ERROR 3: KeyError — key not found in dictionary/DataFrame
    Reason: Accessing a column or key that does not exist.
    Solution: Check available keys with .keys() or .columns before access.
             Use .get() for safe access.

ERROR 4: IndexError — list index out of range
    Reason: Accessing an index beyond the length of a sequence.
    Solution: Check len() before indexing; use negative indices carefully.

ERROR 5: ModuleNotFoundError — No module named 'xyz'
    Reason: Library not installed in the current environment.
    Solution: pip install xyz  (or conda install xyz).

ERROR 6: NaN loss during training (TensorFlow/PyTorch)
    Reason: Learning rate too high, unnormalized data, or unstable activation.
    Solution: Normalize inputs, reduce learning rate, use gradient clipping.

ERROR 7: Data leakage — overly optimistic validation scores
    Reason: Preprocessing (scaling, imputation) fitted on full data before split.
    Solution: Always fit transformers on the training set only, ideally inside
              a scikit-learn Pipeline.[reference:0]
"""

# =============================================================================
# SECTION 7: FILE HANDLING
# =============================================================================

# ---------------------------------------------------------
# 7.1 Reading and Writing Text Files
# ---------------------------------------------------------
print("\n--- 7.1 File I/O ---")
# Write
with open("example.txt", "w", encoding="utf-8") as f:
    f.write("Hello, ML world!\n")

# Read
with open("example.txt", "r", encoding="utf-8") as f:
    content = f.read()
    print("File content:", content.strip())

# =============================================================================
# SECTION 8: ESSENTIAL LIBRARIES FOR MACHINE LEARNING
# =============================================================================

# ---------------------------------------------------------
# 8.1 NumPy — Numerical Computing
# ---------------------------------------------------------
import numpy as np

print("\n--- 8.1 NumPy ---")
arr = np.array([1, 2, 3, 4])
print("Array:", arr)
print("Shape:", arr.shape)          # (4,)
print("Mean:", arr.mean())          # 2.5
print("Reshaped:", arr.reshape(2, 2))  # [[1 2] [3 4]]

# ---------------------------------------------------------
# 8.2 Pandas — Data Manipulation
# ---------------------------------------------------------
import pandas as pd

print("\n--- 8.2 Pandas ---")
data = {
    "feature1": [1.0, 2.0, 3.0],
    "feature2": [4.0, 5.0, 6.0],
    "target": [0, 1, 0]
}
df = pd.DataFrame(data)
print(df)
print("\nSummary statistics:")
print(df.describe())

# ---------------------------------------------------------
# 8.3 Matplotlib — Visualization
# ---------------------------------------------------------
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for scripts
import matplotlib.pyplot as plt

print("\n--- 8.3 Matplotlib ---")
plt.figure()
plt.plot([1, 2, 3], [1, 4, 9], marker="o")
plt.title("Sample Plot")
plt.xlabel("X")
plt.ylabel("Y")
plt.savefig("sample_plot.png")  # Saves to disk
print("Plot saved as sample_plot.png")

# ---------------------------------------------------------
# 8.4 Scikit-learn — Classical ML
# ---------------------------------------------------------
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

print("\n--- 8.4 Scikit-learn ---")
# Generate synthetic data
X_sk = np.random.rand(100, 1) * 10
y_sk = 2.5 * X_sk.squeeze() + np.random.randn(100) * 2

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_sk, y_sk, test_size=0.2, random_state=42
)

# Train
model_sk = LinearRegression()
model_sk.fit(X_train, y_train)

# Predict and evaluate
y_pred_sk = model_sk.predict(X_test)
mse = mean_squared_error(y_test, y_pred_sk)
print(f"Scikit-learn Linear Regression MSE: {mse:.2f}")

# ---------------------------------------------------------
# 8.5 TensorFlow / Keras — Deep Learning (Optional)
# ---------------------------------------------------------
# Uncomment the following lines if TensorFlow is installed.
# import tensorflow as tf
# print("\n--- 8.5 TensorFlow ---")
# model_tf = tf.keras.Sequential([
#     tf.keras.layers.Dense(1, input_shape=(1,))
# ])
# model_tf.compile(optimizer="adam", loss="mse")
# model_tf.fit(X_train, y_train, epochs=5, verbose=0)
# print("TensorFlow model trained (demo).")

# ---------------------------------------------------------
# 8.6 PyTorch — Deep Learning (Optional)
# ---------------------------------------------------------
# Uncomment the following lines if PyTorch is installed.
# import torch
# import torch.nn as nn
# print("\n--- 8.6 PyTorch ---")
# X_tensor = torch.tensor(X_train, dtype=torch.float32)
# y_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
# model_pt = nn.Linear(1, 1)
# criterion = nn.MSELoss()
# optimizer = torch.optim.SGD(model_pt.parameters(), lr=0.01)
#
# for epoch in range(5):
#     optimizer.zero_grad()
#     outputs = model_pt(X_tensor)
#     loss = criterion(outputs, y_tensor)
#     loss.backward()
#     optimizer.step()
# print("PyTorch model trained (demo).")

# =============================================================================
# SECTION 9: COMMON BUGS IN ML PROJECTS — DETAILED EXAMPLES
# =============================================================================

print("\n--- 9. Common ML Bugs ---")

# ---------------------------------------------------------
# BUG 1: Data type mismatch after loading CSV
# ---------------------------------------------------------
"""
Problem:
    A column expected to be numeric is loaded as object (string) due to
    stray characters like "N/A" or "?".
Solution:
    Use pd.to_numeric(col, errors='coerce') to convert, turning invalid
    entries into NaN. Then impute or drop.
Reference:
    Tencent Cloud article on data type inconsistency.[reference:1]
"""
# Simulated example
dummy_series = pd.Series(["1.5", "2.3", "N/A", "4.1"])
converted = pd.to_numeric(dummy_series, errors="coerce")
print("Converted series:")
print(converted)  # [1.5, 2.3, NaN, 4.1]

# ---------------------------------------------------------
# BUG 2: NaN loss during neural network training
# ---------------------------------------------------------
"""
Problem:
    Loss becomes NaN after a few epochs.
Reasons:
    1. Inputs not normalized (values too large).
    2. Learning rate too high.
    3. Inappropriate activation function.
Solution:
    - Standardize features (StandardScaler).
    - Reduce learning rate.
    - Use gradient clipping.
Reference:
    Tencent Cloud article on NaN loss.[reference:2]
"""
print("See solution: standardize data and reduce learning rate.")

# ---------------------------------------------------------
# BUG 3: Data Leakage (Preprocessing before Split)
# ---------------------------------------------------------
"""
Problem:
    Fitting a scaler or selector on the entire dataset before splitting
    inflates validation performance because information from the test set
    leaks into training.
Solution:
    Fit transformers only on X_train, then transform X_test.
    Prefer using Pipeline to encapsulate preprocessing and model.
Reference:
    KDnuggets article on common Python mistakes.[reference:3]
"""
# Correct pattern
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Fit on train only
X_test_scaled = scaler.transform(X_test)        # Transform test
print("Correct scaling: fit on train, transform on test.")

# =============================================================================
# SECTION 10: RECOMMENDED PROJECT STRUCTURE FOR ML
# =============================================================================

"""
A clean project structure improves reproducibility and collaboration.
Below is a widely adopted layout inspired by Cookiecutter Data Science.

ml-project/
├── data/
│   ├── raw/               # Original, immutable data
│   ├── interim/           # Intermediate transformed data
│   ├── processed/         # Final feature sets for modeling
│   └── external/          # Third-party reference data
├── models/                # Serialized models (git-ignored)
├── notebooks/             # Jupyter notebooks for exploration only
│   └── 01-eda.ipynb
├── reports/
│   └── figures/           # Generated plots and reports
├── src/                   # Reusable source code (importable package)
│   ├── __init__.py
│   ├── data/              # Data loading and validation
│   │   ├── make_dataset.py
│   │   └── validate.py
│   ├── features/          # Feature engineering
│   │   └── build_features.py
│   ├── models/            # Training and prediction
│   │   ├── train.py
│   │   └── predict.py
│   └── visualization/     # Plotting utilities
│       └── visualize.py
├── configs/
│   └── config.yaml        # Hyperparameters and paths
├── tests/                 # Unit and integration tests
├── requirements.txt       # Dependencies
├── README.md
└── .gitignore

Key principles:
- Separate code, data, and artifacts.
- Keep notebooks for exploration; move production code to src/.
- Version data with DVC; version code with Git.
- Use config files instead of hardcoding paths/parameters.
Reference:
    ML/AI Project Folder Structures (2026).[reference:4]
"""

# =============================================================================
# SECTION 11: BEST PRACTICES AND TIPS FOR ML IN PYTHON
# =============================================================================

print("\n--- 11. Best Practices ---")
best_practices = [
    "Use virtual environments (venv, conda) to isolate dependencies.",
    "Always split data BEFORE any preprocessing (avoid leakage).",
    "Use Pipeline from scikit-learn to chain preprocessing and model.",
    "Set random seeds for reproducibility (np.random.seed, random_state).",
    "Document functions with docstrings (PEP 257).",
    "Prefer f-strings over .format() for readability.",
    "Handle missing values explicitly (impute or drop).",
    "Monitor for class imbalance (use class_weight or resampling).",
    "Save trained models with joblib or pickle, and version them.",
    "Write unit tests for data processing and model inference.",
]
for i, practice in enumerate(best_practices, 1):
    print(f"{i}. {practice}")

# =============================================================================
# SECTION 12: SUMMARY CHEAT SHEET
# =============================================================================

"""
PYTHON FOR ML — QUICK REFERENCE
===============================

DATA TYPES:
  int, float, str, bool, None
  list, tuple, dict, set

CONTROL FLOW:
  if/elif/else, for, while, break, continue, pass

FUNCTIONS:
  def func(params): ... return value
  lambda x: x**2

OOP:
  class Model:
      def __init__(self, ...): ...
      def train(self, X, y): ...
      def predict(self, X): ...

ERROR HANDLING:
  try/except/finally
  Common errors: TypeError, ValueError, KeyError, IndexError,
                 ModuleNotFoundError, NaN loss, data leakage.

ESSENTIAL LIBRARIES:
  NumPy   -> np.array, np.mean, np.reshape
  Pandas  -> pd.DataFrame, pd.read_csv, df.describe
  Matplotlib -> plt.plot, plt.savefig
  Scikit-learn -> train_test_split, LinearRegression, Pipeline
  TensorFlow -> tf.keras.Sequential, Dense, compile, fit
  PyTorch -> nn.Linear, MSELoss, optimizer.step

PROJECT STRUCTURE:
  data/, src/, models/, notebooks/, configs/, tests/

COMMON BUGS & FIXES:
  - Data type mismatch -> pd.to_numeric(errors='coerce')
  - NaN loss -> normalize inputs, lower learning rate
  - Data leakage -> fit transformers only on training data

BEST PRACTICES:
  - Split before preprocessing.
  - Use pipelines.
  - Set random seeds.
  - Write docstrings and tests.
"""

# =============================================================================
# END OF MANUAL
# =============================================================================

if __name__ == "__main__":
    print("\n=== Python Manual for Machine Learning — Run Complete ===")
