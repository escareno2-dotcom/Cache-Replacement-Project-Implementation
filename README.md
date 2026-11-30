# Two-Space Adaptive Cache Replacement Research
# Two-Space Adaptive Cache Replacement Research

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

### Scientific Computing & ML Stack
- **`numpy`**: For fast numerical processing and array manipulations.
- **`pandas`**: For structured tabular data handling, feature engineering, and collecting evaluation results.
- **`scikit-learn`**: To instantiate, train, and test the `DecisionTreeClassifier` model.
- **`matplotlib`**: For producing evaluation plots comparing hit rates and execution overheads.

---

## 3. Installation and Setup
Since this notebook runs on native Python implementations, no complex C++ dependencies are required. Simply make sure standard data science libraries are installed:

```bash
pip install numpy pandas scikit-learn matplotlib
```

---

## 4. How to Run the Code
### Workflow Execution Steps
1. **Python Cache Systems**: Run the Python definitions cell to load our custom `FIFOCache`, `LRUCache`, and single-tier `MLCache` structures.
2. **Synthetic Dataset Generation & ML Training**: Run the Phase 2 generator. This creates a 30-day synthetic dataset with highly-predictable startup traces, routine usage, and randomized noise, and trains a `DecisionTreeClassifier` on features extracted from Days 0-17.
3. **Two-Space Cache Loading**: Execute the `TwoSpaceCache` class definition to configure our dual-space caching layout.
4. **Simulation & Visualization**: Run the test harness on the remaining test days (Days 25-29) to automatically compare hit rates and execution timings across all five caches, rendering performance comparison charts.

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
