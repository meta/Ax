# Changelog

The release log for Ax.

## [1.4.0] -- Dec 23, 2026

### Compatibility

* **SQL upgrade required for existing databases:** Ax 1.4.0 adds `analysis_card_v2.ttl_timestamp` (#5281). If you use JSON storage or are creating a new database, no action is needed. Otherwise, back up your database, pause writers, and run the statement below **only if** `analysis_card_v2` exists and the column is missing:
  ```sql
  ALTER TABLE analysis_card_v2
    ADD COLUMN ttl_timestamp BIGINT NOT NULL DEFAULT 0;
  ```
  No backfill is needed. After upgrading, verify you can read and save analysis cards before resuming writers.
* Require BoTorch 0.19.0. Install `ax-platform[fully_bayesian]` to use fully Bayesian models, including `Client`'s `method="quality"` generation strategy (#5381).

### Client API (`ax/api`)

* `Client.configure_optimization` supports outcome constraints on objective metrics in multi-objective optimization. Bounds against the optimization direction now remain outcome constraints instead of being misinterpreted as objective thresholds (#5234, #5239).
* `ChoiceParameterConfig` supports `log_scale=True` (#5235, #5307).
* `Client.configure_generation_strategy(fit_tracking_metrics=False)` records tracking metrics without fitting models for them. Model-based analyses are then unavailable for those metrics (#5238).
* `Client.save_to_json_file` writes valid JSON for experiments containing non-finite values such as NaN or infinity, and those values round-trip on load (#5251).
* Weighted outcome constraints such as `cost + 2 * latency <= 10` now retain all their coefficients throughout Ax. Only a standalone `baseline` token indicates a relative constraint; metric names such as `baseline_latency` stay absolute (#5310, #5333, #5334, #5335, #5337).
* Decimal `RangeParameterConfig.step_size` values no longer drift or produce choices above the upper bound (#5358).
* `Client.run_trials` reports unconfigured objective or constraint metrics before launching any trials (#5361).

### Database and Storage (`ax/storage`)

* Stop storing the full prediction grid in new `ContourPlot` cards' DataFrames, reducing SQL payload size without changing how the charts render (#5276).
* Add `ttl_timestamp` to `analysis_card_v2` for analysis cards and groups; see **Compatibility** above for the one-time SQL upgrade statement (#5281).
* Register `Log10` so model configurations that use it can round-trip through storage (#5308).
* Preserve weighted outcome constraints in SQL using existing scalarized-constraint rows, without a schema change for this fix. JSON now writes all outcome constraints as expressions and still reads legacy encodings (#5325, #5326).
* Store metric means and SEMs with more decimal precision in JSON and SQL, so small values are less likely to round to zero (#5327).
* Preserve parameter `backfill_value` and `default_value` through JSON save and load (#5329).

### Core (`ax/core`)

* Add an optional arm-name prefix to `Experiment.new_batch_trial`; trial and arm indices still keep generated names unique (#5252).
* Expose `OutcomeConstraint.is_scalarized` and `OutcomeConstraint.metric_name_to_weight` for inspecting expression-based constraints (#5331, #5332).
* **Breaking for class-based callers:** `ScalarizedOutcomeConstraint(...)` still accepts the legacy constructor arguments, but now returns a plain `OutcomeConstraint`. Replace `isinstance` checks and subclassing of `ScalarizedOutcomeConstraint` with `OutcomeConstraint` and `.is_scalarized`, and use `.metric_weights` instead of `.weights`. Existing JSON and SQL records still load; no schema change is needed for this change (#5336).

### Generation and Adapters (`ax/generators`, `ax/adapter`, `ax/generation_strategy`)

* Store the original, untransformed optimization config on each `GeneratorRun` (#5228).
* Add `ScaleRBFLinearKernel`, which combines local RBF covariance with a linear component (#5233).
* Fix Sobol generation when fast-forwarding by zero, and filter invalid preference-group indices when preparing pairwise data (#5262, #5266).
* Pass generator options through the transfer-learning fallback and handle narrow progression ranges in `MapKeyToFloat` (#5277, #5279).
* Preserve feature order in discrete local search when some parameters are fixed (#5293).
* Let `ExternalGenerationNode` use the same pausing criteria as other generation nodes (#5303).
* Support outcome constraints in preference optimization, including a feasibility-first fallback when no feasible design has been observed (#5324).
* Exclude infeasible arms from top-k Thompson sampling winners and rank regressing arms after non-regressing arms in `EBAshr` (#5343, #5344).
* Keep observation and prediction variance finite for extreme values in the `LogY` transform (#5360).

### Orchestration and Early Stopping

* `Orchestrator` preserves the runner-reported trial status when fetching metrics fails. Incomplete optimization data still counts toward the failure-rate policy. Remove the unused `Metric.recoverable_exceptions` and `Metric.is_recoverable_fetch_e` hooks (#5120, #5287).
* Count comparable learning curves by observed progression, not by the number of completed trials (#5229).
* Add `StabilityGatedEarlyStoppingStrategy`, which stops persistently underperforming trials only after their curves stabilize. A supplied baseline participates in the comparison, even with just one candidate, but cannot itself be stopped (#5250, #5267, #5323).

### Analysis and Visualization (`ax/analysis`, `ax/plot`)

* Fix R-squared display on cross-validation cards (#5231).
* Correct the test-of-no-effect analysis for deterministic data and report missing sample sizes explicitly (#5249).
* Preserve numeric contour arrays when serializing Plotly charts and decode Graphviz SVGs correctly in analysis cards (#5278, #5289).
* Correct marginal-effect standard errors and retain treatment uncertainty for zero relative changes or identical statistics (#5297, #5302, #5304).
* Correct second-order Sobol sensitivity bootstrap indexing (#5338).
* Keep valid Pareto points when only some objectives have thresholds and fix hypervolume reporting for a single selected objective (#5345, #5346).

### Legacy API (`ax/service`)

* The deprecated `AxClient` now uses the modern generation strategy selector for new automatically configured strategies. Unsupported legacy options, including parallelism overrides, now warn rather than taking effect; explicitly supplied and saved strategies are unchanged. Remove `choose_generation_strategy_legacy` (#5364, #5365).

### Benchmarks and Documentation

* Clarify in Getting Started that objective signs control optimization direction and `raw_data` should contain the original metric values (#5284).
* Make benchmark surrogate feature ordering deterministic and retain the last observation at simulated trial completion (#5314, #5315).


## [1.3.0] -- Jun 4, 2026

### Compatibility

* Require BoTorch==0.18.0 (#5216)
  * Requires PyTorch>=2.4.0
  * Utilizes NumPyro for faster fully-Bayesian model fitting, requiring JAX as a dependency

### API Changes (`ax/api`)

* `Client.attach_data` (and therefore `Client.complete_trial`) now auto-registers metrics in `raw_data` that are not part of
  the optimization config as tracking metrics, matching the documented contract. Previously this raised `UserInputError` (#5135)
* `Client.configure_optimization` / objective and outcome-constraint strings now support linear equality constraints (`w^T x == b`) (#5174)

**Docs**
* New example starting an Ax experiment from dataframe data (#5098)

### Core (`ax/core`)

* `Objective` and `OutcomeConstraint` are now expression-based and no longer hold `Metric` instances;
  metrics live only on the `Experiment`. Construct them with an expression string, e.g.
  `Objective(expression="ne1 + 2*ne2")` or `OutcomeConstraint(expression="qps >= 7000")`
  (single, scalarized, and multi-objective are all expressed this way). Old-style constructors still
  work but discard the `Metric` after init. `Objective.metric` is removed -- get a metric's name from
  the expression and look it up via `Experiment.get_metric(name)`. This is a step toward deprecating
  `ScalarizedObjective`, `MultiObjective`, `ScalarizedOutcomeConstraint`, and `ObjectiveThreshold` (#5000, #5122, #5045, #5041)
  Note: We are aware of some edge-case bugs in this setup and we may be iterating on this in future releases.
* `ParameterConstraint` gains a new `equality=` kwarg for linear equality constraints (`w^T x == b`); equality constraints are honored in `SearchSpace` membership checks (#5173, #5175)
* Make all `mark_*` methods on `BaseTrial` no-op when the status is unchanged, and avoid rewriting timestamps when the status is unchanged (#5097, #5074)
* Runner lifecycle for search space editing: new `Runner.update` and `Runner.on_search_space_update` methods, a typed `RunnerConfig` infrastructure, and an `UNSET` sentinel (#5131, #5132, #5133, #5130)
* Support for Language-in-the-Loop labeling trials, with data-freshness hashing/stamping and stale-data handling (#4986, #4992, #5144)
* `AddExecutionViability` transform (lives in adapter; relies on core trial/metric plumbing) (#4547)

### Generation (`ax/generators`, `ax/adapter`, `ax/generation_strategy`)

* Replace Pyro with NumPyro (JAX-backed) for fully Bayesian NUTS inference -- roughly 25x faster fit on CPU with equivalent model quality (#5087)
* Threaded equality constraints from `ParameterConstraint` all the way down to BoTorch (#5176, #5177, #5179, #5178, #5182)
* Open-sourced the Transfer Learning stack: `TransferLearningAdapter` (registered as `Generators.BOTL`) (#5052, #5048, #5096, #5047)
* Heterogeneous TL now defaults to `MultiTaskGP` + `LearnedFeatureImputation` (`ImputedMultiTaskGP`) (#5106, #5183, #5193, #5192)
* Dispatch `qEUBO` for preferential BO (#5093) and support `PairwiseGP` in `ModelList` pipelines (#5092)
* `GenerationStrategy.fit(experiment, data)` public method encapsulating the transition-then-fit pattern (#4922)
* New `InSampleUniformGenerator` for model-free in-sample candidate selection (#4987)
* `FreshLILOLabelCheck` transition criterion and hash-based filtering of stale LILO data in the adapter (#4994, #4993)
* Expand the model space for numeric ordered `ChoiceParameter`s (#5210)

**Breaking**
* Removed the deprecated `steps=` kwarg from `GenerationStrategy.__init__` (use `nodes=`) (#5142)
* Removed the deprecated `use_update` argument to `GenerationStep` (#5187)
* Removed the deprecated `generated_points` argument to `RandomGenerator` (#5186)
* Re-index `TorchOptConfig.objective_thresholds` from `(n_outcomes,)` to `(n_objectives,)` (#5018)

### Analysis (`ax/analysis`, `ax/plot`)

* New `TransferLearningAnalysis` with paste/diff comparison links (#4918, #4980)
* New `UtilityRankingPlot` for preference metrics; preference metrics handled across the analysis layer (#5166, #5165)
* New `NotApplicableStateAnalysisCard` (#5035, #5036, #5051, #5163)
* `SensitivityAnalysisPlot` aesthetic improvements; use total-order sensitivity for high-dimensional experiments (#5015, #5115)

### Storage (`ax/storage`)**

* Add `step_size` to `SQAParameter` class, and as a column to the `parameter_v2` table in the DB (#5212). This will be leveraged in the next version.
* SQLAlchemy 2.0 migration: migrate SQA declarative classes to SA 2.0 `Mapped[T]`, make the SQA store SA 2.0-compatible (#5205, #5201, #5169, #5203, #5206)
* Support equality constraints in JSON and SQA storage (#5181)

### Legacy API (`ax/service`)**
Note: These are deprecated and may be removed in a future release.
* `optimize()` is rewritten as a thin wrapper over `ax.api.client.Client`; the `OptimizationLoop` class is removed. The `optimize()` signature and return type are preserved (#5143)
* Removed `AxClient.get_optimization_trace` -- superseded by `UtilityProgressionAnalysis` (#5168)
* Search space editing on `AxClient`: new `add_parameters`, `update_parameters`, and `disable_parameters` methods to mutate the search space after trials have started; parameter constraints can be added alongside new parameters (#4945, #5023)

### Orchestration (`ax/orchestration`)**

* Removed `Scheduler`, `SchedulerOptions`, and `SchedulerInternalError` -- deprecated since Ax 1.0.0; use the `Orchestrator` instead (#5188)



## [1.2.4] -- Mar 4, 2026

#### Bug Fixes
* Fix incorrect feasibility computation when using `qLogProbabilityOfFeasibility` for MOO — objective weights were applied twice via both the posterior transform and the constraint matrix, leading to incorrect results when only objective thresholds (no outcome constraints) were present (#4935)
* Add defensive `issubclass` guard for acquisition function dispatch to prevent silent fallthrough for future subclasses of `qLogProbabilityOfFeasibility` (#4938)
* Require only opt_config metrics for `prepare_arm_data` to fix `ArmEffectsPlot` failures when tracking metrics are missing (#4957)

#### Other changes
* Bumped pinned [botorch](https://github.com/pytorch/botorch) version to 0.17.2 (#4959). This picks up the following changes from botorch 0.17.2:
  - Support `post_processing_func` in `optimize_with_nsgaii` for post-processing optimization results, e.g., to round discrete dimensions to valid values
* Remove unused `objective_thresholds` parameter from `Acquisition.get_botorch_objective_and_transform` — the parameter was silently discarded (#4939)
* Add `Self` type annotations to clone methods for better type inference in subclasses (#4907)
* Heterogeneous search space utilities for transfer learning benchmarks (#4767)
* Migrate benchmarking state dict files for GPyTorch compatibility (#4916)
* Move `merge_multiple_curves` to Advanced tier in complexity classification (#4949)
* Move `infer_reference_point_from_experiment` and `get_tensor_converter_adapter` to `ax/service/utils/best_point.py` (#4940)
* Replace disclosure triangle with info icon in Bento notebooks for analysis cards (#4956)

## [1.2.3] -- Feb 19, 2026

#### Breaking Changes

**Packack Requirements**
* Python 3.11+ required (#4810)
* Pandas 3.0 upgrade (#4838)
* BoTorch 0.17.0 (#4911)

**Method Removals (non-API)**
* `transition_to` now required on `TransitionCriterion` (#4848) — Users must explicitly specify transition targets
* Removed callable serialization (#4806) — Encoding callables now raises an exception
* Removed legacy classes: `TData` (#4771), `MinimumTrialsInStatus` (#4786), completion criteria (#4850), `arms_per_node` override (#4822)

#### New Features
* **Experiment Lifecycle Tracking**: New `ExperimentStatus` enum (`DRAFT`, `INITIALIZATION`, `OPTIMIZATION`, `COMPLETED`) with automatic status updates from the Scheduler based on generation strategy phase (#4737, #4738, #4891)
* **BOPE (Preference Learning)**: Utility-based traces via PairwiseGP preference models (#4792); `UtilityProgressionAnalysis` support with "User Preference Score" UI (#4793)
* **BONSAI (Pruning)**: New `pruning_target_parameterization` API parameter (#4775); tutorial and documentation added (#4865, #4871)
* `add_tracking_metrics()` method (#4858)
* `TorchAdapter.botorch_model` convenience property (#4827)
* `DerivedParameter` now supports `bool` and `str` types (#4847)
* LLM integration: `LLMProvider`/`LLMMessage` abstractions and `llm_messages` on Experiment (#4826, #4904)
* Improved slice/contour plots: uses status_quo, best trial, center hierarchy (#4841)
* Sensitivity analysis excludes 'step' by default (#4777)
* `ScalarizedOutcomeConstraint` support in feasibility analysis (#4856)

#### Performance
* `DataRow`-backed `Data` class with itertuples — 3.6x faster tensor creation (#4773, #4774, #4798)
* Generation strategy caching: significant speedup in high trial count regimes (#4830)
* Optimization complete logic: O(nodes x TC) to O(TC on current node) (#4828)

#### Bug Fixes
* Fix `GeneratorRun.clone()` not copying metadata (mutations affected original) (#4892)
* Fix OneHot transform not updating hierarchical parameter dependents (#4825)
* Fix Float parameters loaded as ints from SQA (#4853)
* Fix scikit-learn 1.8.0 compatibility with XGBoost (#4816)
* Trials now marked ABANDONED (not FAILED) on metric fetch failure (#4779)
* Baseline improvement healthcheck now shows WARNING instead of FAIL (#4883)

#### Other changes
* Codebase updated to Python 3.11+ idioms: `typing.Self` (#4867), `StrEnum` (#4868), `ExceptionGroup` (PEP 654) (#4877), `asyncio.TaskGroup` (#4878), PEP 604 type annotations (#4912)
* For the complete list of 90+ PRs, see the [GitHub releases page](https://github.com/facebook/Ax/releases)

## [1.2.2] -- Jan 2026

NOTE: This will be the last Ax release before SQLAlchemy becomes a required dependency.

#### Deprecations
* Add deprecation warning to AxClient (#4749)
* Add deprecation warning to 'optimize' loop API (#4697)
* Deprecate Trial.runner (#4460)
* Deprecate TensorboardMetric's `percentile` in favor of `quantile` (#4676)
* Deprecate default_data_type argument to Experiment (#4698)

#### New Features
* Efficient leave-one-out cross-validation for Gaussian processes (#4631)
* Add patience parameter to PercentileEarlyStoppingStrategy (#4595)
* Log-scale support for ChoiceParameter (#4591)
* Support ChoiceParameter in Log transform (#4592)
* Add robust trial status polling to Orchestrator (#4756)
* Expose validation for TL experiments and fetching of candidate TL sources through AxService (#4615)
* Add PreferenceOptimizationConfig with storage layer support (#4638)
* Add PLBO transform and metric ordering validation (#4633)
* Add expect_relativized_outcomes flag to PreferenceOptimizationConfig (#4632)
* Add kendall tau rank correlation diagnostic (#4617)
* Vectorize SearchSpace membership check for performance (#4762)

#### Analyses
* New UtilityProgression Analysis for tracking optimization progress over time (#4535)
* New Best Trials Analysis for identifying top-performing trials (#4545)
* New Early Stopping Healthcheck analysis (#4569)
* New Predictable Metrics Healthcheck analysis (#4598)
* New Baseline Improvement Healthcheck analysis (#4673)
* New Complexity Rating Healthcheck for assessing optimization difficulty (#4556)
* Analysis to visualize experiment generation strategy (#4759)
* Add Pareto frontier display on MOO objective scatter plots (#4708)
* Add Progression Plots for MapMetric experiments to ResultsAnalysis (#4705)
* Add SEM display option to ContourPlot (#4690)
* Add markers to ProgressionPlot line charts (#4693)
* GraphvizAnalysisCard and HierarchicalSearchSpaceGraph visualization (#4616)
* IndividualConstraintsFeasibilityAnalysis replaces ConstraintsFeasibilityAnalysis (#4527)

#### Bug Fixes
* Fix tied trial bug in PercentileESS: use rank() for n_best_trial protection (#4587)
* Fix StandardizeY not updating weights in ScalarizedObjective (#4619)
* Fix StratifiedStandardizeY behavior with ScalarizedObjective & ScalarizedOutcomeConstraint (#4621)
* Fix floating point precision issue in step_size validation (#4604)
* Fix progression normalization logic in early-stopping strategies (#4525)
* Fix dependent parameter handling in Log transform (#4679)
* Drop NaN values in MAP_KEY column before align_partial_results (#4634)
* Filter failed trials from plots (#4725)
* Allow single progression early stopping checks when patience > 0 (#4635)
* Update SOBOL transition criterion to exclude ABANDONED and FAILED trials (#4776)

#### Other changes
* Speed up MapDataReplayMetric (#4654)
* Fast MapData.df implementation (#4487)
* Validate patience <= min_progression in PercentileEarlyStoppingStrategy (#4639)
* Enforce `smoothing` in `[0, 1)` for TensorBoardMetric (#4661)
* Enforce sort_values=True for numeric ordered ChoiceParameter (#4597)
* Add error if PowerTransformY is used with ScalarizedObjective (#4622)
* Support ScalarizedObjective in get_best_parameters with model predictions (#4594)
* Rename model_kwargs -> generator_kwargs (#4668)
* Rename model_gen_kwargs -> generator_gen_kwargs (#4667)
* Rename model_cv_kwargs -> cv_kwargs (#4669)

## [1.2.1] -- Nov 21, 2025
#### Bug fixes
* Improved error messaging for `client.compute_analyses` when certain analyses are
    not yet available (#4441)
* Fix tooltip mismatch bug in `ArmEffectsPlot` (#4479)

#### Other changes
* Bumped pinned [botorch](https://github.com/pytorch/botorch) version to 0.16.1 (#4570)
* Removed deprecated robust optimization functionality (#4493)
* Allow `HierarchicalSearchSpace` to be constructed with multiple root nodes (#4560)

## [1.2.0] -- Oct 24, 2025
#### New features
* `DerivedParameterConfig` allows users to specify parameters which are not tuned,
    instead taking the value of some expression of other tunable parameters (#4454)
* New argument `simplify_parameter_changes` in `client.configure_generation_strategy`
    (defaulted to `False`) which when `True` informs Ax to change as few parameters as
    possible relative to the status quo without degrading optimization performance. Has
    a near-zero effect on generation time (#4409)
* Default to `qLogNParEgo` acquisition function for multi-objective optimization in
    multi-objective optimization when the number of objectives is > 4, leading to
    improved walltime performance (#4347)

#### Bug fixes
* Fix issue during candidate generation involving `MapMetrics` providing progressions
    at different scales i.e. one progression goes up to 10^9 and the other goes up to
    10^6 by normalizing to [0, 1] (#4458)

#### Other changes
* Improve visual clarity in `ArmEffectsPlot` by removing certain elements including
    red "infeasibility" halos and optional cumulative best line (#4397, #4398)
* Instructions on citing Ax included in README.md and [ax.dev](https://ax.dev/) (#4317, #4357)
* New "Using external methods for candidate generation in Ax" tutorial on website (#4298)

## [1.1.2] -- Sept 9, 2025
#### Bug fixes
* Fixed rendering issue in ArmEffectsPlot when the number of arms displayed is greater
    than 20 (#4273)

### Other changes
* Enabled Winsorization transform by default, improving surrogate performance in the
    presence of outliers (#4277)

## [1.1.1] -- Sept 4, 2025
#### Bug fixes
* Correctly filter out observations from Abandoned trials/arms during candidate
    generation (#4155)
* Handle scalarized objectives in ResultsAnalysis (#4193)
* Fix bug in polytope sampler when generating more than one candidate in a batch (#4244)

#### Other changes
* Transition from setup.py to pyproject.toml for builds, modernizing Ax's build
    configuration and bringing it in compliance with PEP 518 and PEP 621 (#4100)
* Add py.typed file, which allows typecheckers like Pyre, mypy, etc. to see Ax's types
    and avoid a TypeStub error when importing Ax (#4139)
* Improve legibility of ArmEffectPlot by modifying legend and x-axis labels (#4220,
    #4243)
* Address logspew in OneHotEncoder transform (#4232)

## [1.1.0] -- Aug 11, 2025
#### New Features
* New option for the `method` parameter in `client.configure_generation_strategy`:
    `quality` -- allows uers to indicate they would like Ax to generate the highest
    quality candidates it is able to at the expense of slower runtime (#4042)
* New logic for deciding which analyses to produce by default in
    `client.compute_analyses` (#4013)
* New parameters in `client.summarize` allow users to filter their summary by trial
    index and/or trial status (#4012, #4118)

#### Bug Fixes
* Allow `client.summarize` to be called without a `GenerationStrategy` being set
    (i.e. before `client.configure_generation_strategy` or `client.get_next_trails`
    has been called.) (#3801)
* Fixed incorrect grouping in `TopSurfacesAnalysis` (#4095)
* Fixed `ContourPlot` failing to compute in certain search spaces with parameter
    constraints (#4124)
* Misc. plotting fixes and improvements

#### Other changes
* Bumped pinned [botorch](https://github.com/pytorch/botorch) version to 0.15.1
* Performance improvements in `SensitivityAnalysis` (#3891)
* Improved optimization performance in constrained optimization settings (#3585)
* Augmented logging in `Client`, early stopping module (#4044, #4108)
