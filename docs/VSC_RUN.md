# Running CreditRiskTFMBench on VSC

Experiment 1 uses wICE, with all timed GPU comparisons on H100. Experiments 2 and 3 use Mindwell B200 GPUs for foundation models and CPUs for the regression and CatBoost baselines. The DATA checkout supplies the experiment code. Each job runs that code in a versioned Apptainer image and writes its numerical results to persistent storage. Use `main` on the workstation, GitHub and the cluster. Before updating the checkout with `git pull --ff-only`, check that it is clean and that running, queued or recoverable jobs have finished using the old source and plans. [Project instructions](../AGENTS.md) · [Research repository template](https://github.com/andreasgoethals/0.-Template/blob/5bfd08215091b1e03f6c78a8ddfbbb1390afd9bd/docs/TEMPLATE.md)

After a fast-forward in DATA, run `git submodule status`. If the library is behind the recorded pin, check that its working tree is clean, that the old commit is preserved upstream and that no jobs need the checkout. Run `git submodule update --init --checkout -- vsc-library` and verify that `git rev-parse HEAD:vsc-library` matches `git -C vsc-library rev-parse HEAD`. Update the pin itself through the Literature workspace when publishing a library release.

For a public website update, [rebuild CreditArena from its Dataset tag](CREDITARENA.md#rebuild-the-space-from-a-public-release). No VSC access is required. To collect an approved Experiment 1 release for private analysis, use the [verified downloader](#download-a-private-release).

## Access and storage

On Windows, renew the VSC SSH certificate in PowerShell with `step ssh login --context VSC` and approve KU Leuven Authenticator. Automated tools inspect the certificate's validity and reuse the native Windows SSH agent. Run a bounded batch-mode probe with `ssh.exe -F none -T`, strict host-key checking, and an LF-delimited script on stdin. Verify both output streams and deliberate exit status 7. On gateways that drop stderr, use remote Python to run Bash, capture stdout, stderr and status as JSON, and verify that the reported status matches SSH. Use the same strict route with batch `sftp.exe` or `scp.exe` and verify file transfers by SHA-256. [Probe and diagnostics](https://github.com/andreasgoethals/0.-Template/blob/5bfd08215091b1e03f6c78a8ddfbbb1390afd9bd/docs/TEMPLATE.md#vsc-access-windows-and-agents)

| Storage | What belongs there |
|---|---|
| DATA, `$VSC_DATA/CreditRiskTFMBench` | Git checkout, configurations, generated Slurm plans, job logs, submission and publication receipts. |
| Lustre PROJECT, project-specific `CreditRiskTFMBench/` | Datasets, checkpoints, versioned SIFs under `runtimes/` and retained numerical results. Use `TABPFN_STAGING_ROOT` to select an allocation explicitly. |
| GPFS PROJECT, project-specific `CreditRiskTFMBench/` | Mindwell runtime, staged inputs, frozen row plans and the published per-fit results for Experiments 2 and 3. |
| Native Mindwell scratch | Job-owned temporary files and model caches for B200 and CPU workers. |
| Native wICE scratch, `$VSC_SCRATCH_LUSTRE1/creditrisktfmbench/` | Job-owned workspaces and temporary caches. Failed jobs can retain evidence or recoverable work here. |

Check byte and file-count quotas with `myquota` before staging weights or results. Maintain a verified independent copy of irreplaceable assets. Use the login service for inspection and submission, and Slurm allocations for model runs and computational debugging. [VSC storage guide](https://docs.vscentrum.be/leuven/tier2_hardware/parallel_filesystems.html)

The host launcher uses `TABPFN_STAGING_ROOT` when set. Otherwise it accepts an explicit allocation root (see [Site overrides](#site-overrides)), or discovers the single existing `CreditRiskTFMBench/` directory in the account's wICE PROJECT allocations. If several match, set the exact root. Set `TABPFN_SLURM_ACCOUNT` to charge a specific allocation. Otherwise Slurm uses `SBATCH_ACCOUNT` or the site's default account.

## Select the experiment environment

Run the following commands from the DATA checkout. The leading profile selects the container and result destination together.

| Use | Profile for `bash scripts/vsc.sh` | Runtime specification | Default worker directory on PROJECT with v1 installed |
|---|---|---|---|
| CreditArena validation and new Experiment 1 runs | `--creditarena` | [Current runtime](../config/vsc/creditarena-runtime.json) | `workers/preflight/output/` or `workers/creditarena/output/` |
| Historical paper deployment | No profile argument | [Paper lock](../config/vsc/runtime.json) · [Installed packages](../config/vsc/requirements.txt) | `results/` |
| Earlier revision methods | `--revision` | [Preflight runtime](../config/vsc/revision-runtime.json) | `workers/preflight/output/` or `workers/revision/output/` |
| New Experiment 1 foundation models | `--tfm-revision` | [TFM runtime](../config/vsc/tfm-runtime.json) · [Installed packages](../config/vsc/tfm-requirements.txt) | `workers/tfm/output/` |
| Versioned Experiment 1 additions | `--versioned-tfm` | [Checkpoints and runtime](../config/vsc/curve-runtime.json) · [PD and LGD methods](../config/experiment1/versioned_methods.yaml) | `workers/versioned/output/` |
| Timing reruns of earlier foundation models and baselines | `--timing` | [Timing image specification](../config/vsc/revision-runtime.json) | `workers/timing/output/` |

For new runs use `--creditarena`. It selects the image built from the curve runtime with only TALENT replaced at the revision in `pyproject.toml`. Historical profiles remain available for reproducing earlier runs. For a new TALENT pin, submit [the image builder](../scripts/build_curve_runtime.sh) in a wICE CPU allocation with the base image path, its SHA-256, the commit and a fresh destination in the same PROJECT runtime directory. Verify the receipt and run Experiment 0 before changing the current lock.

The locks identify the deployed images and their hashes. Model access and checkpoints must be in place before offline compute jobs start. Keep weights and dependencies tied to the intended runtime. The `local` and `hpc` package extras describe installations, while the lock files record what ran. Historical installations that use `scripts/run_all_experiments.sh` or a writable environment have their own paths and runtime requirements.

### Validate the environment

```bash
bash scripts/vsc.sh --creditarena experiment Experiment0 --method LogReg --task pd --no-submit
```

Select one registered method with `--method`. The [Experiment 0 preflight](../config/experiment0/preflight.yaml) uses GMSC for PD and LendingClub LGD for regression. Omit `--task` to check the selected method on both supported tasks, or specify `pd` or `lgd`. Only the requested prepared datasets are needed. The check uses up to 256 rows before splitting, two folds, two Optuna trials for tunable methods and two epochs where applicable. Use a fresh worker destination for a new check. These scores stay outside the benchmark.

Review the plan before switching to `--submit`. Check prediction shapes, publication receipts, timing and memory requirements. A larger public test may be needed for resource estimates. Authors of external methods can first run the [synthetic local checks](CONTRIBUTING.md#try-your-adapter-locally).

### Check a release roster before a rerun

Use the previous private inventory to select methods. For example, before v2, preview all 46 PD and 40 LGD checks in v1 from a fresh worker directory.

```bash
project=$(bash scripts/vsc.sh --project-root)
export TABPFN_RESULTS_ROOT="$project/workers/preflight/v2-check-01/output"
bash scripts/vsc.sh --creditarena experiment Experiment0 --preflight-release v1 --no-submit
```

The planner reads the task and method names from `$project/output/experiment1/releases/v1.json`. It uses the two preflight datasets regardless of the datasets in the inventory. No private portfolio is needed for these fits. The release selector defaults to planning. Add `--task pd` or `--task lgd` to narrow the roster. For an additional registered method, use `--method NAME` instead of `--preflight-release v1`.

After checking the counts and resources, replace `--no-submit` with `--submit`. Review the array logs and publication receipts in `output/experiment0/`. Once the jobs finish, repeat the preview with the same worker directory to list outstanding work. Resolve failed checks before larger runs. A successful preflight only demonstrates execution at the reduced budget. It never schedules Experiment 1 or publishes a release. Unset `TABPFN_RESULTS_ROOT` when done.

### Run Experiment 1

```bash
bash scripts/vsc.sh --tfm-revision experiment Experiment1 --no-submit
```

Preview the generated scripts and the dataset, method and HPO entries in each plan. Compare with the existing queue and result files. Once the selection is final, repeat the command with `--submit`. Filters such as `--task pd --dataset 0008.german --method tabpfn_v3_5` narrow the run. The host submits jobs to wICE and records their IDs. Experiments 2 and 3 have a separate train-only launcher. [Selected methods](../config/experiment1/methods.yaml) · [Notebook analysis](#reproduce-the-notebook-analyses)

Use `bash scripts/vsc.sh --versioned-tfm experiment Experiment1 --no-submit` for the versioned roster. This profile uses the locked checkpoints for Seldon, Kumo Tabular Medium and Small, and TabPFN-3.5-Fast. Kumo Medium and Small use eight ensemble members each. The method IDs keep their results distinct from Kumo Tabular Large and standard TabPFN-3.5. To gate a full sweep on a short H100 preflight, pass its job ID with `--after`.

## Timing the paper methods

Use `bash scripts/vsc.sh --timing experiment Experiment1 --no-submit` to preview the [cost comparison](../config/experiment1/timing_methods.yaml). The profile uses the revision image and writes to the timing worker directory on PROJECT. The comparison uses the original task rosters, folds and trial budgets. New plans use one result per method and dataset. The frozen November timing plans still publish both historical variants for CatBoost and logistic regression. Linear regression and the frozen predictors have no search stage. The current Experiment 1 planner pins GPU tasks to H100 and keeps CPU reference methods on CPU. For frozen legacy planners, disable GPU spreading and pooling explicitly before submission.

Result files use TALENT's `fit_time`, `predict_time` and `hpo_time`, all in seconds. A fit may include model setup and context preparation. Leave unavailable times empty.
Current runtimes also record `validation_predict_time` for validation performed outside the search. Comparisons with earlier native timing records use the common measured phases. A complete four-phase total requires a validation measurement or an explicit zero for a skipped validation prediction.

The Experiment 1 XGBoost search bounds `min_child_weight` to `[0.01, 10]` to avoid trials that preclude tree splits. The LightGBM search enables subsampling with `subsample_freq=1` so its sampled `subsample` values take effect. TALENT runs 20 Optuna trials per fold, optimizing validation AUC for PD and validation R² for LGD. The benchmark applies the corrected search settings to the pinned image and uses the allocated CPU cores for each fit. Preview each CPU sweep with `bash scripts/vsc.sh --timing experiment Experiment1 --method xgboost --no-submit` or `--method lightgbm`. Set `TABPFN_RESULTS_ROOT` to a separate PROJECT directory until the new results are verified.

## Reproduce the notebook analyses

The workstation and wICE PROJECT use the same relative layout. The private Experiment 1 inventory at `output/experiment1/releases/v1.json` identifies each dataset, method, measured timing status, relative path and both SHA-256 checksums. The path is relative to `output/experiment1/results/`. Each directory contains `metrics.json` and `predictions.npz` for all five folds. Keep both files together in private storage. Never upload this tree to GitHub or Hugging Face.

For a new workstation, use the [verified release downloader](#download-a-private-release). Run these commands from the repository root with the workstation environment active.

```powershell
python -m src.utils.releases output --version v1
python -m src.utils.run_notebooks --python (Get-Command python).Source
```

The paper release contains 644 PD and 280 LGD pairs. Its 399 evaluations without reliable timing retain empty fields. The notebooks verify the release before regenerating the fold and method tables in `output/experiment1/summaries/v1/`. Keep the train-only measurements for Experiments 2 and 3 in their own result directories and their row plans in `output/experiment2/manifests/context/` and `output/experiment3/manifests/prevalence/`.

The default run executes 12 general and four paper notebooks. The optional `paper/Benchmark_diagnostics` also requires the paired predictions described in that notebook. `general/Individual_Method_Runner` fits an example model. Select either by name with `python -m src.utils.run_notebooks NAME --no-md --no-captions`. Use `--update-notebooks` to refresh tracked notebooks. Inspect outputs for private paths and identifiers before committing. Without that flag executed copies go to `output/notebooks/<group>/`.

Set `TABPFN_ANALYSIS_ROOT` to an alternative complete output tree and `TABPFN_OUTPUT_ROOT` to redirect reports. Clear worker overrides such as `TABPFN_RESULTS_ROOT` before rebuilding the paper. The notebook inventory stays pinned to v1.

### Download a private release

Use the [VSC access procedure](#access-and-storage) and activate the workstation environment. Replace the host, allocation and digest with those of the approved release. Read the digest independently with `sha256sum` on the VSC release manifest.

```powershell
python -m src.utils.download_release --host USER@login.hpc.kuleuven.be --root /lustre1/project/ALLOCATION/CreditRiskTFMBench/output --version v1 --output output --manifest-sha256 DIGEST
python -m src.utils.check_method --release-root output --version v1
```

The downloader checks the SSH return status and both output streams, verifies the inventory and downloads only missing files by batch SFTP. It checks hashes for existing and incoming files before installing the manifest last. It stops on conflicts. Building or downloading a release requires a filesystem that supports hard links for publication. Keep this directory private. It includes individual outcomes and predictions.

### Prepare another private release

A worker writes a resumable JSON/NPZ pair in a separate work directory. Its original method stem and protocol identity stay intact. Review the intended roster, source receipts, split identity, tuning and runtime before importing. Keep the plan private. Use a copy of the preceding inventory as a starting point, change the top-level `version` and list the **entire** approved roster in `records`. Retain `folds: 5`.

- Leave an unchanged record's `path` at its original version. Its files and checksums are reused.
- For a new evaluation, specify `task`, internal `dataset`, internal `method`, a new `path` such as `pd/german/catboost/v2`, and `source` pointing to the worker JSON relative to the plan. The matching NPZ must have the same stem. Give distinct model checkpoints separate method IDs.

Run `python -m src.utils.releases output --build PRIVATE_PLAN.json` on the system holding the verified worker files. The importer validates fold coverage, identities, held-out targets across methods, predictions, bias, timing and checksums before making the inventory selectable. A sealed version cannot be replaced. Verify the named release on both systems before retiring any worker files. Only copy new pairs and the new inventory. Keep an independent recovery copy. This command never publishes data externally.

## Planning work on wICE

Use one independent Slurm array element per dataset and method when their durations vary widely. When resuming a frozen two-output plan, keep its fit and dependent copy in the same slot. The measured Experiment 1 campaign uses H100 for every GPU job. When using a legacy planner, set `TABPFN_GPU_SPREAD=0` and `TABPFN_WICE_GPU_POOL=0` for both the new models and timing reruns. CPU baselines use the CPU partition. A separate throughput experiment can opt into the A100/H100 pool. Request a walltime that covers **all five folds**, including validation, prediction and publication. A shorter request can improve backfill eligibility for a short job. It also stops a running job at that limit. [wICE resource and partition guide](https://docs.vscentrum.be/leuven/wice_quick_start.html)

| Setting | Effect |
|---|---|
| `TABPFN_WICE_GPU_POOL=1` | Allows eligible full-GPU jobs to use either A100 or H100. Use a common host-core count and check the host and device memory on both. |
| `TABPFN_MAX_CELLS_PER_SLOT=1` | Keeps a dataset–method combination in its own slot when the slot budget permits. |
| `TABPFN_SLOT_TARGET_MINUTES` | Target used for packing work. A long single fit can exceed the target. The revision default is 240 minutes. |
| `TABPFN_MAX_ARRAY_SLOTS` | Maximum planned slots per partition. A revision experiment defaults to 150. |
| `TABPFN_MAX_CONCURRENT` | Positive values cap simultaneous elements in each array. Zero allows Slurm to schedule all eligible elements. |
| `TABPFN_CPU_CORES_PER_TASK`, `TABPFN_GPU_CPUS_PER_TASK` | Host core counts. These jobs receive partition-default memory per core, so reducing cores also reduces host RAM. |

Check the difference between time waiting in the queue and time spent computing. Replace `JOB_ID` below with the array ID from the submission receipt.

```bash
squeue -M wice -u "$USER" -o '%i %j %T %P %M %l %R'
sacct -M wice -X -j JOB_ID --format=JobID,Partition,State,Submit,Start,End,Elapsed,Timelimit,ExitCode
```

Inspect CPU and MaxRSS for the job steps and GPU memory messages in worker stderr. A Slurm hold after a failed launch requires scheduler recovery. A timeout after a job starts calls for measuring progress through the folds. An allocation error during prediction calls for checking the model's inference memory requirements. For a retry, first identify any surviving writer for that same result and preserve its recovery evidence. Compare the revised plan with the list of missing outputs before submitting.

## Publication, collection and recovery

1. **Find the accepted job IDs.** Submission receipts are in `output/manifests/submissions/` on DATA. If a submission was interrupted, reconcile its receipt with Slurm before trying again.
2. **Check the result itself.** An Experiment 1 completion comprises a JSON record with all expected folds and an NPZ prediction archive. The revision worker checks expected prediction members and archive integrity before writing `output/<experiment>/manifests/publications/<job>_<array>.json` on DATA. This receipt records the plan hash, image, workspace and output location.
3. **Resume compatible work.** Reuse the same results directory for the same observations, splits, method settings and runtime. The directory identifies the experiment, task and dataset. The method filename retains the historical `__HPO` suffix for the headline result. The fold field `used_hpo` records whether a search actually ran. They do not encode every scientific setting. A different protocol needs a separate results directory. A completed method can be skipped, while an interrupted fit may need to restart its cross-validation.
4. **Collect the analysis inputs.** Download JSON and NPZ files together, preserving their relative paths and verifying hashes. Verify the private release and run the notebooks on the workstation. See [Reproduce the notebook analyses](#reproduce-the-notebook-analyses) for source selection and report locations.
5. **Retire only the failed attempt's artifacts.** Confirm job ownership, terminal state, other consumers, durable publication and recovery copies. Retain valid results and submission receipts. Remove only the identified job's disposable files and owned temporary workspace.

### Recovering a long Experiment 1 fit by outer fold

A frozen Experiment 1 slot with one fit can run one worker per original outer fold. Each worker reproduces the full split plan and preprocesses its assigned fold. Pass the frozen plan, its zero-based slot, the one-based fold number and the pinned source commit to the recovery command inside its container. Use the `output` directory and separate receipt paths for that runtime. A new container or inference plan needs a separate revision directory and input receipt.

```bash
python -m src.utils.fold_recovery --plan "$PLAN" --slot "$SLOT" --fold "$SLURM_ARRAY_TASK_ID" \
  --source-commit "$RELEASE_COMMIT" --receipt "$RECEIPT"
```

Workers retain verified predictions and measurements in `experiment1/recovery/` on PROJECT. A repeated worker verifies its saved fold. The worker that finds all folds combines them into the usual dataset-level result and any aliases specified by the frozen plan. Fit and inference times come from the original per-fold measurements. Check the fold receipts and the completed JSON/NPZ pair when collecting the result.

For LimiX-2 recovery on H100, a plan using `limix_v2_1016` can set `inference_batch_size` to `"adaptive"` with the TALENT revision pinned in `pyproject.toml`. LimiX tries the full query and reduces its query batch on CUDA resource errors. The training context stays fixed, and the worker rejects results if a resource fallback changes the ensemble. Build a separate immutable image from the existing TFM image with `scripts/build_curve_runtime.sh`. Record the image digest, plan digest and source revision alongside the submission receipts.

## Train-only curves on B200 and CPU workers

Prepare the processed datasets, then use `creditrisktfmbench context-plan` and `creditrisktfmbench prevalence-plan` to write the row plans. The default destination follows `TABPFN_RESULTS_ROOT`. CatBoost and logistic or linear regression are fixed baselines. Use `creditrisktfmbench curve-selection` to compare the Experiment 1 ranking with the confirmed slots in the [methods configuration](../config/experiment2/methods.yaml). Each track uses the three TFMs with the lowest mean dataset rank, with median rank breaking ties. The current PD selection is Causilo 1.5, Seldon and TabPFN-3.5. LGD uses Causilo 1.5, Kumo Tabular Large and Seldon. Experiment 3 inherits the PD selection. Earlier LGD runs for TabPFN-3.5 remain separate from this comparison. Run `creditrisktfmbench experiment Experiment2 --no-submit` and the corresponding Experiment 3 command to freeze each workload. Before the model selection, previews show the total planned fits; a method filter such as `--method tabpfn_v3_5` can freeze an individual confirmed method.

Both experiments run on Mindwell. CatBoost and the regression baselines use the Granite Rapids CPU partition (`batch_graniterapids`). Foundation models use `gpu_b200`. Both partitions read the same row plans, processed arrays and image from GPFS. Build the versioned SIF in a CPU allocation with `scripts/build_curve_runtime.sh BASE_IMAGE BASE_SHA256 TALENT_COMMIT OUTPUT_IMAGE`. In a transfer allocation, run `scripts/stage_curve_inputs.sh LUSTRE_PROJECT GPFS_PROJECT OUTPUT_ROOT IMAGE HF_HOME config/vsc/curve-runtime.json` to stage the selected methods’ inputs and verify them against the Lustre source.

From the clean DATA checkout set `TABPFN_STAGING_ROOT` to the Lustre project and `TABPFN_CURVE_MINDWELL_PROJECT` to its GPFS counterpart. Existing deployments may use `TABPFN_CURVE_GPU_PROJECT` for the same path. Set `TABPFN_CONTAINER_IMAGE`, `TABPFN_CURVE_IMAGE_SHA256`, `TABPFN_SLURM_ACCOUNT` and `TABPFN_HF_HOME` for the verified release. Run `python scripts/submit_curves.py MANIFEST OUTPUT_ROOT --check` to validate the arrays with Slurm. Omit `--check` to submit. Each device can use its own number of slots through `TABPFN_CURVE_CPU_WORKERS` and `TABPFN_CURVE_GPU_WORKERS`. The shared fallback is `TABPFN_CURVE_WORKERS`. Set `TABPFN_CURVE_WALLTIME` for the maximum duration of a slot.

Experiment 2 workers and the CPU baselines use eight host cores. Each Experiment 3 B200 worker requests 24 host cores and 187.5 GiB of host memory for the largest training and test panels.

### Curve results and recovery

Workers commit each completed fit to a private SQLite database. The location depends on the experiment.

```text
experiment2/results/fixed_context/<task>/<dataset>/<method>/points.sqlite3
experiment3/results/fixed_prevalence/pd/<dataset>/<method>/points.sqlite3
```

The `fits` table holds one row per setting, fold and draw, with the original logical name, identity, metadata and checksum. The `predictions` table holds the corresponding compressed NumPy array. A transaction commits both rows together. Workers train independently and lock the method directory only for database access. Keep the database on native storage with working file locks. Never switch to WAL mode, hard-link a live database or copy an active database without its transaction state.

Only offline, read-only analysis snapshots may share database hard links. The reader opens these as immutable and refuses writes.

Count fits by the rows in `fits`. Compare completed identities with the submitted manifest. A full roster may still include methods awaiting selection. Repeating the launch skips queued and finished workers. An interrupted worker checks each saved identity and prediction checksum before skipping the fit. Preserve the frozen plans, receipts, runtime and checkout for resumable campaigns.

After all writers stop, keep row plans and databases together. Run `python scripts/migrate_curves.py verify OUTPUT_ROOT` at each end of a transfer and compare the per-group counts and digests. The command reads every prediction. Use a CPU allocation on VSC. For a single point, call `src.utils.curve_store.read_fit(path, name)` with the database path and the logical name, for example `context-50-fold-1-draw-1`.

For an older one-file-per-fit campaign, run the following in a stopped, writable output tree with an independent backup. These steps do not delete any source data.

```bash
python scripts/migrate_curves.py source OUTPUT_ROOT > source.json
python scripts/migrate_curves.py convert OUTPUT_ROOT > converted.json
python scripts/migrate_curves.py verify OUTPUT_ROOT > verified.json
```

Compare all three inventories and the independent copy before retiring any loose fit. Each digest covers the sorted logical names, exact metadata strings and uncompressed NumPy prediction bytes. Keep row-plan NPZs and all Experiment 1 prediction archives. During conversion, avoid running notebooks or workers against a mixed directory. Archived NPZ-only snapshots remain readable.

### Site overrides

`TABPFN_STAGING_ROOT` names the complete project-specific directory. Alternatively, `TABPFN_PROJECT_ROOT` or `VSC_PROJECT_ROOT` names an allocation root beneath which the launcher expects `CreditRiskTFMBench/`. A revision `TABPFN_RESULTS_ROOT` must resolve to a suitable PROJECT path distinct from the paper results. The container profile binds the project inputs and model cache, uses a versioned PROJECT SIF and runs offline. `TABPFN_CONTAINER_PYTHON` and `TABPFN_APPTAINER_MODULE` select the image interpreter and site module when required. The historical `legacy` profile and `TABPFN_CACHE_ROOT` remain available for earlier deployments.
