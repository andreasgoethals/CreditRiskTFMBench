"""Numbered manuscript figures, in reading order, with their publication captions.

One entry can span several exported PDFs. The filenames determine panel order.
The notebook display and LaTeX index both use this list.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.data.dataset_names import display_name


@dataclass(frozen=True)
class PaperFigure:
    number: str
    panels: tuple[str, ...]
    caption: str
    subcaptions: tuple[str, ...] = ()


FIGURES = (
    PaperFigure(
        "1", ("lgd_target_hists",),
        "Realized LGD in seven portfolios. Bars show the share of observations in bins of width 0.025. "
        r"The last bin includes losses of 100\%. The kernel density estimate uses the same scale. "
        "Solid and dashed vertical lines mark the mean and median.",
    ),
    PaperFigure(
        "2", ("pd_bar_mean_auc",),
        "Predictive performance across 14 PD datasets. Bars give equal weight to each dataset's five-fold "
        "mean AUC. Bar colors identify model families. TFM names appear in red.",
    ),
    PaperFigure(
        "3", ("lgd_bar_mean_r2",),
        "Predictive performance across 7 LGD datasets. Bars give equal weight to each dataset's five-fold "
        "mean $R^2$. Bar colors identify model families. TFM names appear in red.",
    ),
    PaperFigure(
        "4", ("pd_cd_auc", "lgd_cd_r2"),
        "Exploratory Nemenyi comparisons of the best-ranked TFM, boosting and deep learning "
        "methods with logistic or linear regression. Lower mean ranks are better. Horizontal bars "
        r"connect methods within one critical difference at $\alpha=0.05$.",
        ("PD (AUC, 14 datasets)", "LGD ($R^2$, 7 datasets)"),
    ),
    PaperFigure(
        "5", ("pd_pama_min2wins",),
        "Share of first places by AUC across 70 PD test folds (PAMA). Tied leaders split one "
        "win equally. Parentheses give credited wins. The red box includes TFMs below the two-win "
        "display threshold.",
    ),
    PaperFigure(
        "6", ("lgd_pama_min2wins",),
        "Share of first places by $R^2$ across 35 LGD test folds (PAMA). Tied leaders split "
        "one win equally. Parentheses give credited wins. The red box includes TFMs below the "
        "two-win display threshold.",
    ),
    PaperFigure(
        "7", ("pd_selected_calibration_summary",),
        "Portfolio-level calibration across 14 PD datasets. Each dot represents one dataset. The "
        "left panel compares observed and predicted default rates. The right shows paired "
        "differences in percentage points. Positive values indicate underprediction. Boxes span "
        r"the middle 50\%.",
    ),
    PaperFigure(
        "8", ("lgd_selected_calibration_summary",),
        "Portfolio-level calibration across seven LGD datasets. Each dot represents one dataset. "
        "The left panel compares observed and predicted mean losses. The right shows paired "
        "differences in percentage points. Positive values indicate underprediction. Boxes span "
        r"the middle 50\%.",
    ),
    PaperFigure(
        "9", ("pd_cost_quality_auc",),
        "PD efficiency frontier across 14 datasets. We average folds within datasets, then take the "
        "median total time and mean AUC across datasets. The staircase joins the best scores attainable "
        "at each time budget. The right panel enlarges the dashed region.",
    ),
    PaperFigure(
        "10", ("lgd_cost_quality_r2",),
        "LGD efficiency frontier across 7 datasets. We average folds within datasets, then take the "
        "median total time and mean $R^2$ across datasets. The staircase joins the best scores attainable "
        "at each time budget. The right panel enlarges the dashed region.",
    ),
    PaperFigure(
        "11", ("pd_fixed_context_average",),
        "PD learning curves across nine datasets. Each fold uses the same 6,000 test observations at all training "
        "sizes. We average AUC over training draws within each fold, then over five folds and finally "
        "over datasets.",
    ),
    PaperFigure(
        "12", ("lgd_fixed_context_average",),
        "LGD learning curves across four datasets. Each fold uses the same 927 test observations at all training "
        "sizes. We average $R^2$ over training draws within each fold, then over five folds and finally "
        "over datasets.",
    ),
    PaperFigure(
        "13", ("pd_fixed_prevalence_average",),
        "PD discrimination across six datasets. Training and test sets retain all non-defaults as the "
        r"target default rate varies from 0.25\% to 15\%. Each dataset contributes its five-fold mean AUC "
        "with equal weight.",
    ),
    PaperFigure(
        "S1", ("processed_dataset_overview_slide",),
        "Dimensions and outcomes of the 21 processed datasets. The first three panels use logarithmic "
        "scales. Cell counts include missing predictor values and exclude the target. The last panel "
        "shows the default rate for PD and mean realized loss for LGD.",
    ),
    PaperFigure(
        "S2", ("pd_bar_mean_brier", "pd_bar_mean_f1"),
        "Probability estimates and classification decisions across 14 PD datasets. Lower Brier scores "
        "(top) and higher $F_1$ scores (bottom) are better. Each dataset contributes its five-fold mean "
        "with equal weight.",
    ),
    PaperFigure(
        "S3", ("lgd_bar_mean_pearson_corr",),
        "Pearson correlation between predicted and realized LGD. Bars average the five-fold means of the "
        "seven datasets with equal weight. Higher values indicate stronger positive linear association.",
    ),
    PaperFigure(
        "S4", ("pd_heatmap_auc",),
        "Five-fold mean AUC for 46 methods on 14 PD datasets. Rows follow decreasing mean score across "
        "datasets. Greener cells indicate higher scores on a common scale.",
    ),
    PaperFigure(
        "S5", ("lgd_heatmap_r2",),
        "Five-fold mean $R^2$ for 40 methods on 7 LGD datasets. Rows follow decreasing mean score across "
        "datasets. Greener cells indicate higher scores on a common scale. Yellow marks $R^2=0$.",
    ),
    PaperFigure(
        "S6", ("pd_paired_foundation_gains_auc", "lgd_paired_foundation_gains_r2"),
        "Paired gains over tuned CatBoost. Each dot is a TFM's five-fold mean score minus "
        "CatBoost's on the same dataset. Lines span the observed range and diamonds mark means. "
        "Wins count datasets with a strictly positive gain.",
        ("PD (14 datasets)", "LGD (7 datasets)"),
    ),
    PaperFigure(
        "S7", ("pd_causilo_vs_catboost_scatter_auc", "lgd_causilo_vs_catboost_scatter_r2"),
        "Causilo 1.5 against tuned CatBoost. Each point compares five-fold means on one dataset. Points "
        "above the diagonal favor Causilo 1.5.",
        ("PD (AUC)", "LGD ($R^2$)"),
    ),
    PaperFigure(
        "S8", ("pd_causilo_vs_LogReg_scatter_auc", "lgd_causilo_vs_LinearRegression_scatter_r2"),
        "Causilo 1.5 against logistic regression for PD and linear regression for LGD. Each point "
        "compares five-fold means on one dataset. Points above the diagonal favor Causilo 1.5.",
        ("PD (AUC)", "LGD ($R^2$)"),
    ),
    PaperFigure(
        "S9", (
            "pd_top3_tfm_vs_catboost_sizetrend_auc",
            "lgd_top3_tfm_vs_catboost_sizetrend_r2",
            "pd_top3_tfm_vs_catboost_imbalancetrend_auc",
        ),
        "Each point compares the mean score of the three best-ranked TFMs with tuned CatBoost on "
        "one dataset. The gain is the score difference divided by the absolute CatBoost score. "
        "Fitted slopes give the change in gain in percentage points (pp) per tenfold increase in "
        "size or one percentage point of default rate.",
        ("PD by portfolio size", "LGD by portfolio size", "PD by default rate"),
    ),
    PaperFigure(
        "S10", ("pd_ranking_auc",),
        "Mean rank across 14 PD datasets. On each dataset, methods are ranked by five-fold mean AUC, with "
        "rank 1 for the highest score and average ranks for ties. Each dataset has equal weight.",
    ),
    PaperFigure(
        "S11", ("lgd_ranking_r2",),
        "Mean rank across 7 LGD datasets. On each dataset, methods are ranked by five-fold mean $R^2$, "
        "with rank 1 for the highest score and average ranks for ties. Each dataset has equal weight.",
    ),
    PaperFigure(
        "S12", ("pd_rank_matrix_auc",),
        "Ranks of 46 methods within each PD dataset by five-fold mean AUC. Green marks the best ranks. "
        "Ties share the average of the positions they occupy. Rows follow increasing mean rank.",
    ),
    PaperFigure(
        "S13", ("lgd_rank_matrix_r2",),
        "Ranks of 40 methods within each LGD dataset by five-fold mean $R^2$. Green marks the best ranks. "
        "Ties share the average of the positions they occupy. Rows follow increasing mean rank.",
    ),
    PaperFigure(
        "S14", ("pd_winloss",),
        "Pairwise win rates for 46 methods on 14 PD datasets. Each cell shows the percentage of datasets "
        "on which the row method has a strictly higher five-fold mean AUC than the column method. Ties "
        "count as wins for neither method.",
    ),
    PaperFigure(
        "S15", ("lgd_winloss",),
        "Pairwise win rates for 40 methods on 7 LGD datasets. Each cell shows the percentage of datasets "
        "on which the row method has a strictly higher five-fold mean $R^2$ than the column method. Ties "
        "count as wins for neither method.",
    ),
    PaperFigure(
        "S16", ("pd_per_dataset_prediction_density_p1",),
        "Out-of-fold default probabilities for Bank Loan Status, Cobranded, German Credit and "
        "GMSC. Each ridge is scaled to its own peak and uses up to 20,000 observations per outcome. "
        "Dashed lines mark observed default rates.",
    ),
    PaperFigure(
        "S17", ("pd_per_dataset_prediction_density_p2",),
        "Out-of-fold default probabilities for HackerEarth, HMEQ, Home Credit and LendingClub. "
        "Each ridge is scaled to its own peak and uses up to 20,000 observations per outcome. Dashed "
        "lines mark observed default rates.",
    ),
    PaperFigure(
        "S18", ("pd_per_dataset_prediction_density_p3",),
        "Out-of-fold default probabilities for Loan Default Prediction, MicroFinance, Myhom and "
        "Taiwan Credit Card. Each ridge is scaled to its own peak and uses up to 20,000 observations per "
        "outcome. Dashed lines mark observed default rates.",
    ),
    PaperFigure(
        "S19", ("pd_per_dataset_prediction_density_p4",),
        "Out-of-fold default probabilities for Thomas and Vehicle Loan. Each ridge is scaled to "
        "its own peak and uses up to 20,000 observations per outcome. Dashed lines mark observed default "
        "rates.",
    ),
    PaperFigure(
        "S20", ("lgd_per_dataset_prediction_density_p1",),
        "Out-of-fold predictions for the four largest LGD datasets. Shading shows the joint "
        "density of predicted and realized losses, estimated from up to 20,000 observations per panel. "
        "Above the diagonal, realized losses exceed predictions.",
    ),
    PaperFigure(
        "S21", ("lgd_per_dataset_prediction_density_p2",),
        "Out-of-fold predictions for the three smallest LGD datasets. Shading shows the joint "
        "density of predicted and realized losses. Above the diagonal, realized losses exceed "
        "predictions.",
    ),
    PaperFigure(
        "S22", ("pd_cost_by_phase",),
        "PD compute time by phase. Bars show medians across datasets of five-fold means. Totals are "
        "computed within folds, so the phase medians need not sum to the median total.",
    ),
    PaperFigure(
        "S23", ("lgd_cost_by_phase",),
        "LGD compute time by phase. Bars show medians across datasets of five-fold means. Totals are "
        "computed within folds, so the phase medians need not sum to the median total.",
    ),
    PaperFigure(
        "S24", ("pd_inference_per_1000",),
        "Inference time by method and PD dataset. Each cell averages five test batch times after scaling "
        "each to 1,000 observations. Rows follow increasing median time across datasets. Darker cells indicate "
        "longer times.",
    ),
    PaperFigure(
        "S25", ("lgd_inference_per_1000",),
        "Inference time by method and LGD dataset. Each cell averages five test batch times after "
        "scaling each to 1,000 observations. Rows follow increasing median time across datasets. Darker cells "
        "indicate longer times.",
    ),
    PaperFigure(
        "S26", ("pd_cost_quality_auc_inference", "lgd_cost_quality_r2_inference"),
        "Inference-time frontiers for PD (top) and LGD (bottom). We scale each test batch to 1,000 observations "
        "and average over folds. Across datasets we take the median time and mean score. Outlined methods "
        "are Pareto efficient. The right panels enlarge the dashed regions.",
    ),
    PaperFigure(
        "S27", ("pd_fixed_context_design", "lgd_fixed_context_design"),
        "Training draws per fold in Experiment 2. Dots mark the evaluated sample sizes. Within a fold and "
        "draw, smaller samples are nested in larger ones. All methods use the same observations.",
        (
            "PD (9 datasets, 6,000 test observations per fold)",
            "LGD (4 datasets, 927 test observations per fold)",
        ),
    ),
    PaperFigure(
        "S28", ("pd_fixed_context_gaps", "lgd_fixed_context_gaps"),
        "Mean paired gains of Causilo 1.5 on nine PD datasets (top) and four LGD datasets "
        "(bottom). Each difference is calculated within a dataset before averaging across "
        "datasets. Positive values favor Causilo 1.5. Vertical scales differ between panels.",
    ),
    PaperFigure(
        "S29", ("pd_fixed_context_relative", "lgd_fixed_context_relative"),
        "Learning curves relative to each method's highest mean score over the training sizes tested. A "
        r"value of 100\% denotes that method's own peak. Negative values arise when mean $R^2$ is "
        "negative.",
        ("PD (9 datasets)", "LGD (4 datasets)"),
    ),
    PaperFigure(
        "S30", ("pd_fixed_context_datasets",),
        "Learning curves for nine PD datasets. Each point averages AUC over training draws within each "
        "fold and then over five folds. Test observations stay fixed within each fold. Vertical scales vary by "
        "dataset.",
    ),
    PaperFigure(
        "S31", ("lgd_fixed_context_datasets",),
        "Learning curves for four LGD datasets. Each point averages $R^2$ over training draws within each "
        "fold and then over five folds. Test observations stay fixed within each fold. Vertical scales vary by "
        "dataset.",
    ),
    PaperFigure(
        "S32", ("pd_fixed_prevalence_gaps",),
        "Mean paired AUC gains of Causilo 1.5 across six datasets. Each difference uses the same training "
        "and test observations for both methods at a given default rate. Positive values favor Causilo 1.5.",
    ),
    PaperFigure(
        "S33", ("pd_fixed_prevalence_relative",),
        "At each default rate, we express mean AUC across the six datasets as a percentage of the "
        r"method's own highest mean AUC. Methods can reach 100\% at different rates and with "
        "different AUCs.",
    ),
    PaperFigure(
        "S34", ("pd_fixed_prevalence_datasets",),
        "Five-fold mean AUC on each of six PD datasets. Only the number of defaults varies within each "
        "training and test fold. Vertical scales vary by dataset.",
    ),
    PaperFigure(
        "S35", ("creditarena_pd", "creditarena_lgd"),
        "The five highest-ranked methods for each task in CreditArena v1. Dots mark the mean score across "
        "datasets, thick bands the middle 50\\% of datasets and thin lines the full range. Top 3 counts the "
        "datasets on which a method ranks among the best three. Fold wins gives the share of test folds on "
        "which it scores highest.",
        ("PD: mean AUC across 14 datasets", "LGD: mean $R^2$ across seven datasets"),
    ),
)

# Separate diagnostics accompany the benchmark and are excluded from the manuscript index.
DIAGNOSTICS = (
    PaperFigure(
        "R1", ("default_counts",),
        "Number of defaults in the first test fold of Taiwan Credit Card. The first bar shows the "
        "original count. The other bars show three of the 296 target rates, with the implied counts "
        "rounded to the nearest loan. The same 4,672 non-defaulting loans remain at every rate.",
    ),
    PaperFigure(
        "R2", ("mitra_versions",),
        "Improvement from Mitra v1 to Mitra-v2 on the same portfolios. Each dot shows the five-fold mean "
        "score of Mitra-v2 minus that of Mitra v1 on one dataset. The panels use different scales for AUC "
        "and $R^2$.",
    ),
    PaperFigure(
        "R3", ("timing",),
        "Predictive performance and compute time for selected PD and LGD methods. Total time "
        "adds up HPO, Train/Fit, and Inference. We scale "
        "inference time to 1,000 observations. After averaging the five folds per dataset, we report "
        "mean scores and median times across datasets. Both time axes are logarithmic. TFMs ran on an "
        "NVIDIA H100 GPU and conventional methods on Intel Xeon Sapphire Rapids CPUs.",
    ),
    PaperFigure(
        "R4", ("portfolio_bias",),
        "Portfolio bias in percentage points. We subtract the predicted mean from the observed mean and "
        "average the five folds within each portfolio. Blue indicates overprediction and orange "
        "underprediction. Lines span the smallest and largest portfolio biases. The columns give the "
        "mean signed and mean absolute biases across portfolios.",
    ),
    PaperFigure(
        "R5", ("vehicle_benchmark",),
        "Sensitivity to documented overlap. Panel A excludes GMSC, Taiwan Credit Card and Vehicle Loan "
        "in the second row. Panel B shows the difference in five-fold mean AUC between checkpoints on "
        "each PD dataset. The diamond marks Vehicle Loan, the only dataset listed for Real-TabPFN. The "
        "dashed line marks the mean for the other 13.",
    ),
    PaperFigure(
        "R6", ("vehicle_context",),
        "Does continued pretraining give the same head start as 96 extra labels? On the left we use "
        "observed defaults on Vehicle Loan and on the right simulated outcomes on private predictors. "
        "The top row shows mean test AUC across five folds. The bottom row shows the gain over TabPFNv2 "
        "on the base sample, computed within each fold and then averaged. Symbols overlap where the "
        "means are close. Both tasks use the same CPU runtime.",
    ),
    PaperFigure(
        "R7", ("negative_r2",),
        "Why $R^2$ can be negative on a test fold. Each dot shows AutoInt's sum of squared "
        f"errors on one test fold of {display_name('LGD6')} as a percentage of the sum obtained by predicting the "
        "test-fold mean. At 100\\% the two sums are equal and $R^2$ equals zero. Points to the right "
        "give negative $R^2$.",
    ),
    PaperFigure(
        "R8", ("hmeq_checks",),
        "HMEQ test AUC on the same five folds. Panel A uses a narrow scale. We rescore fixed TabPFN-3.5 "
        "predictions on subsets of observations and refit TabPFN-3 with and without debt-to-income. Panel B "
        "shows the controls on a wider scale. Dots mark means. On the two shuffled rows, capped lines "
        "span the five fold scores. The vertical line at 0.5 marks chance.",
    ),
    PaperFigure(
        "R9", ("paired_gains",),
        "Improvements over tuned CatBoost for the model highlighted in the original submission "
        "(TabPFN-3) and the leader in the revision (Causilo~1.5). Each symbol shows a difference in "
        "five-fold mean scores on one dataset. Positive values favor the TFM. We order datasets by the "
        "gain of Causilo~1.5 within each task. The scales differ for AUC and $R^2$.",
    ),
    PaperFigure(
        "R10", ("label_counts",),
        "Labeled training and test observations per fold in the revised small-sample experiment. "
        "Each tick on the logarithmic scale marks a training size. Test observations stay fixed within each "
        "fold. The lower panel reports the number of training samples drawn per fold at each size.",
    ),
)
# New figures of the response letter, drawn by notebooks/paper/Response_letter.ipynb.
# Figures R1 and R2 repeat Figures 9, 10 and S26.
RESPONSES = (
    PaperFigure(
        "R3", ("response_portfolio_bias",),
        "Portfolio bias on the revised benchmark. Each dot is one portfolio (mean of five folds). "
        "An asterisk marks the two TFMs highlighted in the original submission.",
    ),
    PaperFigure(
        "R4", ("response_checkpoint_gain",),
        "AUC gain from continued pretraining on real data, by PD dataset (five-fold means). Only "
        "Vehicle Loan appears in the documented pretraining data of Real-TabPFN.",
    ),
    PaperFigure(
        "R5", ("response_exposure_curves",),
        "Test for a head start on Vehicle Loan. Lines show means over five folds and shaded areas the "
        "range across folds. The dashed line shows what TabPFNv2 gains from 100 extra labeled observations.",
    ),
    PaperFigure(
        "R6", ("response_paired_gains",),
        "Gain over tuned CatBoost on each dataset (five-fold means) for the leader in the revision and "
        "for TabPFN-3. Values above zero favor the TFM.",
    ),
)
BY_PANEL = {name: figure for figure in (*FIGURES, *DIAGNOSTICS, *RESPONSES) for name in figure.panels}


def panel_caption(stem: str) -> str:
    """Identify each panel inline and give the shared caption once, after the last."""
    figure = BY_PANEL[stem]
    index = figure.panels.index(stem)
    number = figure.number
    if len(figure.panels) > 1 and not figure.subcaptions:
        # Stacked panels share a single caption and have no letter labels.
        if stem != figure.panels[-1]:
            return ""
    elif len(figure.panels) > 1:
        number += chr(ord("a") + index)
    text = f"**Figure {number}.**"
    if figure.subcaptions:
        text += " " + figure.subcaptions[index]
    if stem == figure.panels[-1]:
        if figure.subcaptions:
            text += f"\n\n**Figure {figure.number}.**"
        text += " " + figure.caption
    return text.replace(r"\%", "%").replace("$R^2$", "R²").replace("$F_1$", "F₁")
