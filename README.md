# Cache-Replacement-Project-Implementation
## 1. Project Overview
### In-Depth Research Objectives
This project explores the intersection of traditional caching heuristics and machine-learning-driven eviction strategies. Cache replacement is a fundamental computer systems problem; while classical approaches like Least Recently Used (LRU) and First-In-First-Out (FIFO) are computationally lightweight, they cannot adapt to complex access pattern changes. 

Our research introduces and evaluates the **Two-Space ML Cache** architecture, which partitions the cache into two distinct regions:
- **Space A (Predictive Tier)**: Occupies a configurable portion of the cache (e.g., 20%). It holds blocks predicted to have high future reuse probability.
- **Space B (LRU Tier)**: Occupies the remainder (e.g., 80%). It manages items using low-overhead LRU heuristics.

### The ML Advantage & Latency Tradeoff
By applying machine learning models (such as Decision Trees) to dynamically predict whether an object will be reused in the near future, we can bypass admission for one-time-use items (noise) and prioritize critical items. However, invoking ML inference on every access or eviction is computationally prohibitive. The Two-Space ML Cache addresses this by using selective inference, making predictions primarily during promotions, demotions, or eviction candidates in Space A, minimizing performance bottlenecks while maintaining high hit rates.

---

## 2. Dependencies
To execute this simulation framework, the following external packages are required:

### Core System Libraries
- **`libcachesim-python`**: A highly optimized C++ library with Python bindings used to evaluate baseline algorithms on large traces.

### Scientific Computing & ML Stack
- **`numpy`**: For fast numerical processing and array manipulations.
- **`pandas`**: For structured tabular data handling, feature engineering, and collecting evaluation results.
- **`scikit-learn`**: To instantiate, train, and test the `DecisionTreeClassifier` model.
- **`matplotlib`**: For producing evaluation plots comparing hit rates and execution overheads.

---

## 3. Installation and Setup
### Step-by-Step Installation
Execute the following shell commands to install `libcachesim` along with the standard PyData library dependencies. 

```bash
# Install the optimized libcachesim framework
pip install -q git+https://github.com/cacheMon/libCacheSim-python.git

# Install supporting scientific libraries
pip install numpy pandas scikit-learn matplotlib
```

---

## 4. How to Run the Code
### Workflow Execution Steps
1. **Environment Setup**: Open the Google Colab environment or your local Jupyter Notebook. Make sure the dependencies are successfully built and imported.
2. **Baseline Evaluations**: Run the initial cells to fetch public MSR traces (via S3 URI) and evaluate classical behaviors (FIFO, LRU) over different cache size ratios.
3. **Synthetic Dataset Generation**: Generate a simulated multi-day workload mimicking realistic application access patterns, including high-frequency startup sequences, recurring access flows, and irregular noise.
4. **Model Training**: Construct feature matrices consisting of access frequency, recency, days seen, and startup hit ratios to train a `DecisionTreeClassifier`.
5. **Simulation Comparison**: Execute the test harness across the final evaluation partition (Days 25-29) to measure hit rates and computational runtimes across classical, always-on ML, selective ML, and Two-Space ML strategies.
6. **Visual Analysis**: Review the output charts to inspect the execution time versus cache hit rate tradeoffs.

---

## 5. Repository Contents & Architectures

### `FIFOCache`
- **Description**: A pure Python implementation of a First-In-First-Out replacement cache.
- **Internals**: Employs a `collections.deque` and a companion Python `set` to achieve true $O(1)$ lookup and eviction complexity, avoiding the performance degradation seen with naive array-based implementations.

### `LRUCache`
- **Description**: A pure Python implementation of the Least Recently Used replacement policy.
- **Internals**: Built around a `collections.OrderedDict`. When an item hits, it moves to the end of the dictionary in $O(1)$ time, and older items are evicted from the front in $O(1)$ time.

### `MLCache`
- **Description**: A machine-learning-augmented single-tier cache.
- **Internals**: Can operate in two modes: `Always-On` (runs model inference to find the worst candidate for eviction during every cache full state) and `Selective` (applies fast-path heuristics for cold items before falling back to model inference).

### `TwoSpaceCache`
- **Description**: Our novel dual-tier adaptive replacement cache.
- **Internals**: Splits cache capacity between `Space A` (evaluated and managed via predictive probability) and `Space B` (ordered by recency). It employs admission bypass logic (if a newly missed object is predicted to have a very low reuse rate, it is skipped entirely) and handles active promotion/demotion between tiers based on the Decision Tree's confidence threshold outputs.
