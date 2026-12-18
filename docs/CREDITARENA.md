# Publishing CreditArena

The [Space](https://huggingface.co/spaces/AndreasG2001/CreditArena) displays the [Experiment 1 releases](https://huggingface.co/datasets/AndreasG2001/CreditArena). The [contribution guide](CONTRIBUTING.md) explains how to propose methods and datasets. The steps below are for maintainers with authorized access to private results.

## Download a private release

Use the [VSC access procedure](VSC_RUN.md#access-and-storage) and activate the workstation environment. Replace the host, allocation and digest with those of the approved release. Read the digest independently with `sha256sum` on the VSC release manifest.

```powershell
python -m src.utils.download_release --host USER@login.hpc.kuleuven.be --root /lustre1/project/ALLOCATION/CreditRiskTFMBench/output --version v1 --output output --manifest-sha256 DIGEST
python -m src.utils.check_method --release-root output --version v1
```

The downloader checks the SSH return status and both output streams, verifies the inventory and downloads only missing files by batch SFTP. It checks hashes for existing and incoming files before installing the manifest last. It stops on conflicts. Building or downloading a release requires a filesystem that supports hard links for publication. Keep this directory private. It includes individual outcomes and predictions.

## Review and publish

1. Test new methods or datasets with [Experiment 0](CONTRIBUTING.md). For reviewed fixed-setting adapters, follow the [private method procedure](CONTRIBUTING.md#evaluate-a-reviewed-private-method). Use a new [private release](VSC_RUN.md#prepare-another-private-release) for any official change. Keep distinct checkpoint versions as separate methods. Include each method on every dataset for its task.
2. Check disclosure permissions and register only public aliases, labels and families in [catalog.json](../creditarena/catalog.json). Review the measurement lists in [arena.py](../src/utils/arena.py). Some combinations of aggregate measures reveal portfolio statistics such as prevalence. Require permission for this level of disclosure before uploading.
3. Build a preview in a new directory outside the checkout. Serve only the generated Space folder.

```bash
python -m src.utils.arena --version v1 --preview ../creditarena-preview
python -m http.server 8000 --bind 127.0.0.1 --directory ../creditarena-preview/space
```

Open [the preview](http://127.0.0.1:8000). Check all aliases and headers in the sibling `dataset` folder, fold coverage, timing gaps, test statistics and both task views. An empty time is unavailable. Zero search time indicates a skipped search. The Space reports times per complete fold. The full v1 selection also offers the [published inference medians](../creditarena/inference-v1.json) per 1,000 observations from [Table 9](../output/All_Results.md). The Space cannot recalculate these rates for a subset because fold sizes stay private.

4. Authenticate with `hf auth login` using write access to both CreditArena repositories. Run the following from the checkout after review.

```bash
python -m src.utils.arena --version v1 --publish
```

The exporter regenerates a fixed list of files in memory. It never uploads the preview or private directories. For each task, dataset and method it writes one CSV of five fold summaries. It verifies the Hub file list and content hashes, creates an immutable release tag by convention and builds the Space from those same verified CSV bytes. A repeated command checks the tag and can refresh the interface without changing the scores. Edits made directly on the Hub do not trigger this workflow. Use this command for every release.

The public Dataset uses Git tags to preserve earlier results. Unchanged files retain their paths. The Space keeps earlier public snapshots in its version picker. Use the latest tag for a website update. A different set of scores needs a new tag. If publication stops after the Dataset commit, fix the reported error and rerun the command with the same verified inputs. Check the live release, both task counts and the Dataset link afterwards.

## Interface checks

The [static site](../creditarena/) runs entirely in the browser. The leaderboard averages the five folds first. Ranks and normalization use all methods with complete measurements on the selected datasets. Family and search filters change visibility. The family test selects representatives on the same data it compares, so it is exploratory.

- **Leaderboard** shows the overall position, the selected summary, the number of datasets with rank at most three and the share of fold wins. Ties split a fold win equally. The chart can show min–max whiskers. For one dataset, the range covers the original five folds.
- **Head to head** compares two methods or displays a win/loss matrix. The row method wins a dataset if its five-fold mean is strictly better. Ties count for neither method and remain in the denominator. The colour reflects wins minus losses, so an all-tie cell is neutral. Select a cell to inspect the two methods.
- **Score matrix** shows scores or ranks by method and dataset. **Datasets** lists [public dataset profiles](../creditarena/datasets-v1.json) from the published v1 report. Only approved benchmark results appear for private portfolios. Register profiles separately for each new release after disclosure review.
- **Efficiency frontier** recalculates the frontier among visible methods with complete timings. Performance and time have separate controls. The defaults match the paper’s mean performance and median time across datasets. Lower left is better. The steps show the best performance attainable within a time budget. Time uses a log axis unless you select linear or a time is zero.
- **Notebook · four panels** pairs each overview with a close-up. The outlined region follows the close-up as you pan and zoom. Use the wheel, pinch or +/− to zoom, drag or press arrow keys to pan and press Home to reset. Select **Locate** to highlight a method or **SVG** to save a chart.

Check that both PD and LGD work on desktop and a narrow screen. Try a metric with missing measurements, a single dataset, the family test, a CSV download and the public form and confidential draft for both contribution types. Verify a pinned v1 preview against the public report before refreshing the Space.

Run `python -m pytest tests` from the checkout. Node.js enables the JavaScript numerical checks. The browser has no build tool or third-party script dependency.
