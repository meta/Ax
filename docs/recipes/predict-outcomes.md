# Predicting Outcomes for New Parameterizations

Once Ax has fitted a surrogate model to your experiment data, you can use `Client.predict` to estimate metric outcomes and uncertainties for candidate parameterizations without running new trials.

## Introduction

During an optimization loop, you may want to evaluate what the current surrogate model expects for specific parameter combinations—for example, to compare candidate settings before committing resources to a real evaluation, or to inspect model predictions around promising regions of the search space.

`Client.predict` accepts a list of parameterizations and returns the predicted mean and standard error of the mean(SEM) for each metric.

## Prerequisites

We will assume you are already familiar with [basic Ax usage](../tutorials/getting_started/index.mdx).

## Setup

Before calling `predict`, instantiate a `Client`, configure your experiment and optimization objective, and run enough trials for the `GenerationStrategy` to progress past non-predictive initialization nodes (such as `CenterOfSearchSpace` and `Sobol`) to a predictive `GenerationNode` (such as `MBM`).

Calling `predict` before reaching a predictive node raises an `UnsupportedError`.

```python
from ax.api.client import Client
from ax.api.configs import RangeParameterConfig

client = Client()
client.configure_experiment(
    name="predict_example",
    parameters=[
        RangeParameterConfig(name="x1", bounds=(0.0, 1.0), parameter_type="float"),
        RangeParameterConfig(name="x2", bounds=(0.0, 1.0), parameter_type="float"),
    ],
)
client.configure_optimization(objective="score")
```

## Steps

1. Run enough trials to reach a predictive `GenerationNode`
2. Call `client.predict` with the parameterizations you want to evaluate
3. Read the predicted mean and SEM for each metric

### 1. Run enough trials to reach a predictive `GenerationNode`

By default, Ax begins with initialization trials before transitioning to a model-based node (`MBM`) on subsequent calls to `get_next_trials`. Run trials until the `GenerationStrategy` transitions and fits its surrogate model:

```python
for _ in range(6):
    for trial_index, parameters in client.get_next_trials(max_trials=1).items():
        client.complete_trial(
            trial_index=trial_index,
            raw_data={"score": parameters["x1"] + parameters["x2"]},
        )
```

Note that if you loaded existing data using `attach_trial` and `complete_trial` (see [Adding Existing Data](../recipes/existing-data.md)), the `GenerationStrategy` still needs a call to `get_next_trials` to transition to a predictive `GenerationNode` and fit the surrogate model before `client.predict` can be used.

### 2. Call `client.predict` with your candidate parameterizations

Pass a list of parameterization dictionaries to `client.predict`. Each dictionary must include a value for every parameter defined in the experiment's search space:

```python
points = [
    {"x1": 0.25, "x2": 0.25},
    {"x1": 0.5, "x2": 0.5},
]
predictions = client.predict(points=points)
```

### 3. Read the predicted mean and SEM

`client.predict` returns a list of dictionaries in the same order as `points`.  
Each dictionary maps every metric name to a `(mean, sem)` tuple:

```python
for point, prediction in zip(points, predictions):
    mean, sem = prediction["score"]
    print(f"{point} -> predicted score: {mean:.3f} +/- {sem:.3f}")
```

## Minimal Working Example

Putting everything together:

```python
from ax.api.client import Client
from ax.api.configs import RangeParameterConfig

client = Client()
client.configure_experiment(
    name="predict_example",
    parameters=[
        RangeParameterConfig(name="x1", bounds=(0.0, 1.0), parameter_type="float"),
        RangeParameterConfig(name="x2", bounds=(0.0, 1.0), parameter_type="float"),
    ],
)
client.configure_optimization(objective="score")

# Run enough trials to transition from initialization to a predictive node (MBM)
for _ in range(6):
    for trial_index, parameters in client.get_next_trials(max_trials=1).items():
        client.complete_trial(
            trial_index=trial_index,
            raw_data={"score": parameters["x1"] + parameters["x2"]},
        )

points = [
    {"x1": 0.25, "x2": 0.25},
    {"x1": 0.5, "x2": 0.5},
]
predictions = client.predict(points=points)

for point, prediction in zip(points, predictions):
    mean, sem = prediction["score"]
    print(f"{point} -> predicted score: {mean:.3f} +/- {sem:.3f}")
```