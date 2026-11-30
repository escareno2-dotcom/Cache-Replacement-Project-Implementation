# Cache-Replacement-Project-Implementation
ML Cache Replacement optimization
Two-Space Adaptive Cache Replacement Research
Project Overview
This project simulates and evaluates advanced cache replacement algorithms, comparing traditional heuristics (FIFO, LRU) against Machine Learning-augmented approaches. Specifically, it introduces a Two-Space ML Cache architecture that combines a small predictive tier (Space A) with a larger LRU tier (Space B) to minimize inference latency while maximizing hit rates using a Decision Tree model.

Dependencies
Python 3.8+
libcachesim (via GitHub)
numpy
pandas
scikit-learn
matplotlib
Installation and Setup
To install the necessary dependencies, particularly the custom cache simulation library, run the following in your environment:

pip install -q git+https://github.com/cacheMon/libCacheSim-python.git
pip install numpy pandas scikit-learn matplotlib
How to Run
Clone this repository and open the provided Jupyter Notebook.
Run the notebook cells sequentially.
The notebook will automatically:
Install libcachesim.
Run baseline trace evaluations (MSR traces).
Generate a 30-day synthetic trace with startup and noise patterns.
Train the Decision Tree classifier.
Simulate the custom Python implementations (FIFO, LRU, Always-On ML, Selective ML, Two-Space ML).
Output execution time and hit rate comparison charts.
Repository Contents
Cache Simulation Notebook: The core notebook containing all class definitions, training routines, and evaluation loops.
FIFOCache & LRUCache: Pure Python  O(1)  implementations.
MLCache: A cache integrating a scikit-learn Decision Tree for eviction decisions.
TwoSpaceCache: The novel split-architecture cache designed to bypass cold data and reduce ML inference overhead.
