// Pandoc template for the official Typst "charged-ieee" IEEE conference
// template (https://github.com/typst/templates/tree/main/charged-ieee).
//
// Usage (see Makefile):
//   pandoc paper.md \
//     --from markdown+smart \
//     --template ieee-template.typ \
//     --to typst \
//     --pdf-engine typst \
//     --resource-path figures \
//     -o paper.pdf
//
// Pandoc metadata (YAML front matter in paper.md) is mapped to the named
// arguments of the `ieee()` function from the charged-ieee package. Only
// the `bibliography` field is handled natively by Typst (not by pandoc's
// citeproc): citation keys in the Markdown (`[@key]` / `@key`) are passed
// through untouched by pandoc and resolved by Typst against
// `references.bib` using Typst's built-in "ieee" citation style, which the
// charged-ieee package already selects internally.
#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [GeoEnergy: Adaptive Gated Fusion of Frozen CLIP Embeddings for
Multi-Horizon Energy Price Forecasting],
  authors: (
    (
      name: "Shashank Ashoka",
      department: [College of Computer Science, Mathematics, and Natural
Sciences],
      organization: [University of Maryland],
      location: [College Park, Maryland, USA],
      email: "shashk09\@umd.edu",
    ),
    (
      name: "Giacinto Paolo Saggese",
      department: [College of Computer, Mathematical, and Natural
Sciences],
      organization: [University of Maryland],
      location: [College Park, Maryland, USA],
      email: "gsaggese\@umd.edu",
    ),
  ),
  abstract: [Forecasting energy returns is difficult because market
prices reflect changing supply, demand, macroeconomic conditions, and
geopolitical events. We study whether frozen CLIP representations of
energy headlines add predictive information to a numerical forecasting
backbone. GeoEnergy aggregates news over five trailing time windows and
learns commodity- and horizon-specific residual corrections with bounded
gates. We evaluate WTI crude oil, Brent crude oil, and Henry Hub natural
gas over 1, 5, 21, 63, 126, and 252 quote sessions in a retrospective
V6.4 replay. Across 126 model–commodity–horizon evaluations,
next-session changes are negligible. At 63 and 126 sessions, the
CLIP-only branch reduces RMSE for WTI and Brent by up to 13.24%; these
gains are exploratory and their reported pointwise bootstrap intervals
do not establish a general advantage. At 252 sessions, the combined
gated-news model leaves the oil forecasts unchanged and reduces Henry
Hub RMSE by 11.88% relative to the frozen V9 numerical forecast. The
annual oil forecasts remain worse than the zero-return comparator.
Overlapping targets, retrospective model development, and limited annual
sample size require independent temporal validation. The results
indicate that performance varies by commodity, horizon, and fusion
variant; they do not establish causal news effects or state-of-the-art
performance.

],
  index-terms: ([Energy Price Forecasting], [CLIP], [Multimodal
Learning], [Time-Series Forecasting], [Gated Residual
Fusion], [Financial Natural Language Processing]),
  bibliography: bibliography("references.bib"),
  figure-supplement: [Fig.],
)

= Introduction
<introduction>
Energy commodities are fundamental to the global economy, influencing
industrial production, transportation, inflation, and economic
stability. Among these commodities, crude oil and natural gas exhibit
substantial price variability driven by complex interactions between
supply–demand dynamics, macroeconomic conditions, geopolitical
developments, and market expectations. Accurate forecasting of energy
prices consequently remains an important research problem across
computational finance, econometrics, and machine learning.

A fundamental challenge in energy price forecasting lies in the limited
predictive information available from historical price observations
alone. Traditional statistical and machine learning approaches primarily
rely on numerical features derived from historical returns, momentum,
volatility, and other market indicators. However, these representations
may inadequately capture emerging developments that have yet to manifest
in observable price movements. Furthermore, structurally different
economic events can produce similar historical price patterns while
having substantially different implications for future market behavior.
Kilian #cite(<kilian2009>) demonstrated the importance of distinguishing
between supply-driven and demand-driven oil price shocks, highlighting
the heterogeneous economic mechanisms underlying commodity price
fluctuations.

Financial news provides an alternative source of information by
capturing developments surrounding production decisions, international
conflicts, economic policies, supply disruptions, and changes in global
consumption. Prior research has demonstrated that the predictive
relevance of such information varies considerably across event
categories and temporal horizons. Brandt and Gao #cite(<brandtgao2019>)
investigated the relationship between macroeconomic and geopolitical
news and crude oil markets, finding that geopolitical developments
exhibit stronger immediate market reactions, whereas macroeconomic
information demonstrates greater predictive relevance over longer
horizons. These observations motivate an important research question:
#emph[Can semantic representations of financial news provide incremental
predictive information beyond historical commodity prices, and does
their effectiveness depend on the forecasting horizon?]
#link("https://www.sciencedirect.com/science/article/pii/S0927539819300076")[sciencedirect.com]

Recent advances in representation learning have enabled the extraction
of high-dimensional semantic features from unstructured textual data.
Contrastive Language–Image Pre-training (CLIP), introduced by Radford et
al. #cite(<radford2021>), learns transferable representations by
aligning visual and textual information through contrastive learning on
approximately 400 million image–text pairs. Although originally
developed for vision–language tasks, CLIP\'s independently accessible
text encoder provides a mechanism for extracting contextual
representations from natural-language descriptions without task-specific
fine-tuning. Its applicability to financial forecasting, however,
remains an empirical question, particularly because its pretraining
objective does not explicitly encode financial sentiment, economic
causality, or the directional implications of market events.
#link("https://proceedings.mlr.press/v139/radford21a")[proceedings.mlr.press]

Consider, for example, the headlines #emph["OPEC announces additional
production cuts"] and #emph["OPEC announces an increase in crude oil
production."] Both describe semantically related events involving the
same organization, commodity, and economic mechanism. Nevertheless,
their potential implications for future oil prices differ substantially.
A general-purpose semantic encoder may assign similar representations to
these headlines despite their opposing economic implications.
Additionally, aggregating large volumes of heterogeneous news into a
single daily representation may dilute economically relevant
information, particularly when significant market developments coexist
with routine reporting. These challenges motivate the development of
forecasting mechanisms capable of regulating the contribution of textual
information according to its historical predictive utility.

In this work, we introduce #strong[GeoEnergy], a multimodal energy
forecasting framework that integrates frozen CLIP text representations
with historical commodity price dynamics through #strong[adaptive gated
residual fusion]. The proposed framework maintains a numerical
forecasting backbone trained on the available historical price series
and introduces a complementary news-based regression model that
estimates residual forecasting errors. To capture information operating
at different temporal scales, headline representations are aggregated
across historical windows of 7, 30, 90, 180, and 365 calendar days. An
adaptive, commodity-specific gating mechanism subsequently determines
the contribution of the learned textual correction using previously
observed forecasting errors.

The resulting forecasting formulation can be expressed as

$ hat(y)_(t comma h)^(lr((a))) eq f_theta^(lr((a comma h))) lr((bold(X)_t)) plus alpha_(t comma h)^(lr((a))) g_phi.alt^(lr((a comma h))) lr((bold(Z)_t)) comma quad quad lr((1)) $

where $bold(X)_t$ denotes historical numerical price features,
$bold(Z)_t$ represents aggregated textual embeddings and news-volume
features, $a$ denotes the commodity, and $h$ represents the forecasting
horizon. The adaptive coefficient
$alpha_(t comma h)^(lr((a))) in bracket.l 0 comma 1 bracket.r$ regulates
the contribution of the news-derived residual correction. When the
estimated predictive contribution of news is insufficient, the framework
can revert to the underlying price-only forecast.

We evaluate GeoEnergy across three major energy commodities West Texas
Intermediate (WTI) crude oil, Brent crude oil, and Henry Hub natural gas
using six forecasting horizons corresponding to 1, 5, 21, 63, 126, and
252 trading sessions. The matched V6.4 evaluation comprises 126
model–commodity–horizon configurations, 7,398 matched origin–target
rows, and 51,786 evaluated predictions, enabling a systematic
investigation of numerical forecasts, semantic representations, headline
volume, and adaptive fusion.

The V6.4 replay shows that results depend on commodity, horizon, and
fusion variant. Next-session changes are negligible. The CLIP-only
branch reduces WTI and Brent RMSE at 63 and 126 sessions, while the
combined gated-news branch reduces annual Henry Hub RMSE by 11.88%
relative to the frozen V9 forecast. Annual oil predictions are unchanged
by the gate and remain worse than the zero-return comparator. Because
long-horizon targets overlap, we treat these retrospective comparisons
as exploratory and require independent temporal validation before
drawing broader conclusions #cite(<boudoukh2005>).

== Research Contributions
<research-contributions>
The principal contributions of this work are summarized as follows:

- #strong[Multimodal energy forecasting.] We investigate the
  transferability of frozen CLIP-ViT-L/14 textual representations to
  energy return forecasting through the integration of historical market
  observations and unstructured financial news.

- #strong[Multi-scale temporal representation.] We develop a temporal
  aggregation strategy that captures news information across five
  historical windows, enabling the representation of both recent
  developments and longer-term economic narratives.

- #strong[Adaptive gated residual fusion.] We introduce a
  commodity-specific residual forecasting framework that dynamically
  regulates the contribution of textual information while preserving the
  full-history numerical forecasting backbone.

- #strong[Systematic multi-horizon evaluation.] We conduct an extensive
  empirical evaluation across three energy commodities and six
  forecasting horizons, examining how the predictive relevance of
  semantic information changes with the temporal scale of prediction.

- #strong[Controlled ablation analysis.] We independently investigate
  the contributions of semantic embeddings, headline volume, residual
  modeling, and adaptive gating through seven forecasting
  configurations, providing evidence regarding the incremental
  predictive value of textual information.

= Problem Formulation
<problem-formulation>
We study whether the content of energy news improves forecasts of
commodity returns beyond what can be predicted from past prices and
headline volume. Our primary task is to predict next-session returns for
West Texas Intermediate (WTI) crude oil and Henry Hub natural gas. We
include Brent crude oil as an additional benchmark and examine how the
predictive value of news varies with the forecast horizon.

== Forecast Target and Information Set
<forecast-target-and-information-set>
Let $P_t^(lr((a)))$ denote the spot price of commodity $a$ at the close
of trading session $t$. For a horizon of $h$ trading sessions, we define
the cumulative log return as

$ y_(t comma h)^(lr((a))) eq log lr((P_(t plus h)^(lr((a))) / P_t^(lr((a))))) dot.basic quad quad lr((2)) $

The primary task uses $h eq 1$. The extended evaluation considers
$h in brace.l 1 comma 5 comma 21 comma 63 comma 126 comma 252 brace.r$.
At each forecast origin $t$, the price features $bold(X)_t$ use
observations through the close of session $t$. To avoid ambiguity about
publication times, we use only headlines observed before the calendar
date of that session. A headline observed on Friday is therefore first
eligible at Monday’s close if Monday is the next trading session.

We distinguish two sources of information in the news. Let $bold(C)_t$
summarize headline volume and let $bold(E)_t$ summarize headline content
using the frozen CLIP text encoder #cite(<radford2021>). The news
representation in Eq. (1) combines these features as
$bold(Z)_t eq lr([bold(C)_t semi bold(E)_t])$. Separating these inputs
allows us to test whether the words in the headlines improve forecasts
beyond the number of headlines published.

== Forecasting Objective and Evaluation
<forecasting-objective-and-evaluation>
For each commodity and horizon, we seek a forecast that minimizes
expected squared error on future observations. We estimate predictive
performance on a common chronological test set $cal(T)_(a comma h)$ for
all models in each comparison. For model $m$, the empirical root mean
squared error is

$ R M S E_(a comma h) lr((m)) eq sqrt(1 / lr(|cal(T)_(a comma h)|) sum_(t in cal(T)_(a comma h))^() lr((y_(t comma h)^(lr((a))) minus hat(y)_(t comma h)^(lr((a comma m)))))^2) dot.basic quad quad lr((3)) $

Here $hat(y)_(t comma h)^(lr((a comma m)))$ is the forecast issued by
model $m$ at session $t$. Each model fit uses only training targets
whose outcomes were observed before the fitting cutoff. This restriction
matters at longer horizons because a return that begins before the
cutoff may end after it.

We quantify the incremental value of model $m$ relative to a baseline
$b$ by the percentage reduction in forecast error,

$ G_(a comma h) lr((m comma b)) eq 100 lr((1 minus frac(R M S E_(a comma h) lr((m)), R M S E_(a comma h) lr((b))))) dot.basic quad quad lr((4)) $

A positive gain indicates lower RMSE. We first compare the combined
model with a price-only baseline to measure the overall contribution of
news. We then compare it with a model that retains prices and headline
counts but excludes CLIP embeddings. This second comparison isolates the
incremental predictive value of the text representation within the
chosen forecasting framework.

The next-session comparison is the primary evaluation. We treat longer
horizons as exploratory because adjacent forecasts share much of the
same return window. In particular, consecutive 252-session targets share
251 one-session returns.

= Related Work
<related-work>
== Energy Price Forecasting
<energy-price-forecasting>
A news event can move the price of oil immediately and still offer
little information about tomorrow’s return. Kilian #cite(<kilian2009>)
distinguishes oil supply shocks from changes in aggregate demand and
oil-specific demand. Brandt and Gao #cite(<brandtgao2019>) show why this
distinction matters for forecasting. In their sample, geopolitical news
elicited a strong immediate price response, whereas news about
macroeconomic fundamentals predicted oil returns over longer horizons.
These findings motivate evaluating the same headline representation at
multiple horizons.

The choice of benchmark also affects how we interpret a forecast.
Alquist et al. #cite(<alquist2011>) use a no-change forecast as a
benchmark for oil prices. In log-return space, this corresponds to
predicting zero. We retain this benchmark alongside a regression on
historical prices because a model can improve on the regression while
still underperforming the zero-return forecast.

== Financial Sentiment and Headline Representations
<financial-sentiment-and-headline-representations>
FinBERT #cite(<araci2019>) adapts a pretrained language model to
financial sentiment classification. CrudeBERT #cite(<kaplan2023>) takes
a commodity-specific approach by incorporating economic reasoning about
supply and demand into the interpretation of oil news. The distinction
matters when an event affects market participants differently. An
increase in production may be favorable news for a producer while
placing downward pressure on the market price of crude oil.

GeoEnergy examines how far a general-purpose representation can transfer
to this setting. CLIP #cite(<radford2021>) learns to associate images
with their captions. Its training objective provides no explicit
supervision about the direction of commodity returns. We therefore
freeze the text encoder and estimate the relationship between headline
features and subsequent returns from historical observations. A separate
model retains headline counts but omits the embeddings, allowing us to
measure what the representation adds beyond changes in reporting volume.

== Pretrained Models for Time-Series Forecasting
<pretrained-models-for-time-series-forecasting>
Time-LLM #cite(<jin2023>) maps patches of numerical observations into a
representation that a frozen language model can process. Time-VLM
#cite(<zhong2025>) combines temporal retrieval with images and textual
descriptions derived from the time series. These methods illustrate how
a pretrained model can interpret alternative representations of a
numerical history.

In GeoEnergy, the text comes from independently published news. This
changes the empirical question. A headline may describe a development
absent from the price history, or it may summarize a price movement
already captured by the numerical features. We test whether prior
headlines help predict the errors of a price-only model.

== Adaptive Fusion and Evaluation
<adaptive-fusion-and-evaluation>
The Temporal Fusion Transformer #cite(<lim2019>) uses feature selection
and gating to suppress components that contribute little to a forecast.
GeoEnergy applies a gate to a single quantity, the correction estimated
from news. For each commodity and horizon, we update its weight using
earlier forecasts whose outcomes have become observable. A zero weight
recovers the price-only forecast.

Our ablations compare this approach with an unrestricted news correction
and a gated correction trained only on prices. Together with the
headline-count control, these comparisons separate the effects of text
features, an additional regression stage, and adaptive weighting.
Following the concerns about overlapping returns raised by Boudoukh et
al. #cite(<boudoukh2005>), we treat the longer-horizon comparisons as
exploratory. The primary evaluation remains next-session forecasting for
WTI and Henry Hub.

= Dataset and Preprocessing
<dataset-and-preprocessing>
We first compared general and financial news on identical forecast dates
to measure how often each source provided relevant headlines. We then
built a separate global news archive for multi-horizon forecasting. We
kept these experiments distinct because each source defines a news
observation differently.

#figure([#image("figures/geoenergy_data_pipeline.png")],
  caption: [
    Dataset construction and news processing pipeline
  ]
)

#strong[Figure 1.] Overview of the GeoEnergy dataset construction and
processing pipeline. (a) Contextual filtering and ticker-based
extraction of ABC News and FNSPID for preliminary forecasting
benchmarks. (b) Construction of the global energy-news corpus from
GDELT, followed by commodity-specific routing, frozen CLIP encoding, and
multi-scale temporal aggregation.

== Market Data and Return Construction
<market-data-and-return-construction>
We obtained daily spot prices from the U.S. Energy Information
Administration through FRED #cite(<eiafred>). West Texas Intermediate
(DCOILWTICO) and Henry Hub (DHHNGSP) serve as the primary targets. Brent
(DCOILBRENTEU) provides a second crude oil benchmark. We sorted quotes
chronologically and excluded missing or nonpositive prices from
logarithmic transformations. We computed returns using Eq. (2). A
trading session refers to an observed price date, so a single return can
span a weekend or holiday.

The original benchmark combined lagged returns with five-session
momentum and trailing 20-session volatility. We separated chronological
training, validation, and test partitions by five observations. The
extended price model used cumulative returns over 5, 21, 60, 126, and
252 sessions and volatility over 21, 60, and 252 sessions.

== General News and Contextual Filtering
<general-news-and-contextual-filtering>
We began with 1,244,184 Australian Broadcasting Corporation headlines
from A Million News Headlines #cite(<abcnews>), spanning 2003–2021. A
case-insensitive search with word boundaries retrieved approximately
11,724 broad candidates. Of these, 6,305 matched explicit oil or gas
terms. Contextual filters excluded unrelated uses such as cooking oils
when no petroleum context was present. We kept broader geopolitical
terms in a separate audit pool.

The source-wide audit identified 5,987 direct-energy candidates. The
date-restricted 2010–2021 forecasting experiment selected 2,970
headlines. These counts describe different periods. On the Henry Hub
test dates, ABC supplied usable text on just 23 of 600 observations.

== Financial News and Duplicate Mentions
<financial-news-and-duplicate-mentions>
We queried two hosted FNSPID tables #cite(<fnspid>) containing
13,057,514 and 15,549,299 rows. Using DuckDB over HTTP, we retrieved
88,333 rows associated with 15 energy-company tickers. Topic filtering
yielded 23,671 candidate mentions. Because a story can be linked to
several firms, we deduplicated article, date, and headline records
before aggregation. Removing 11,069 repeated mentions left 12,602 unique
candidates, including 12,205 direct-energy items.

#strong[Table 1. Original test observations with eligible news. Each row
compares sources on identical forecast dates.]

#align(center)[#table(
  columns: 4,
  align: (col, row) => (left,left,left,left,).at(col),
  inset: 6pt,
  [#strong[Target]], [#strong[Test period]], [#strong[ABC]],
  [#strong[FNSPID]],
  [WTI],
  [Jul 2019–Dec 2021],
  [91/581 (15.66%)],
  [525/581 (90.36%)],
  [Henry Hub],
  [Aug 2019–Dec 2021],
  [23/600 (3.83%)],
  [338/600 (56.33%)],
)
]

FNSPID improved coverage for both targets. Its ticker-based selection
still favors listed companies and can miss events with no direct link to
an energy equity. This limitation motivated a broader collection
strategy.

== Building the Global Energy News Archive
<building-the-global-energy-news-archive>
Our initial GDELT Global Knowledge Graph (GKG) pilot #cite(<gdeltgkg>)
recovered four 15-minute snapshots. We excluded this pilot from the
ABC–FNSPID comparison. For the subsequent GeoEnergy experiments, we
assembled 75 monthly partitions from October 2019 through December 2025.
The historical manifest preserves the record identifier, observation
timestamp, headline, oil and gas indicators, year, source batch, and
translation flag.

We separated article occurrences from unique headline text. The
occurrence table preserves when a headline enters each commodity series.
A lookup table lets repeated text reuse a single embedding. This
separation preserves the timing of repeated coverage while avoiding
redundant encoder passes.

#strong[Table 2. Expanded GDELT archive. Daily counts deduplicate
headlines within each commodity and date. The same headline can appear
on multiple dates or in both groups.]

#align(center)[#table(
  columns: 2,
  align: (col, row) => (left,left,).at(col),
  inset: 6pt,
  [#strong[Inventory measure]], [#strong[Count]],
  [GKG batches represented],
  [184,671],
  [Article occurrences],
  [820,056],
  [Distinct record identifiers],
  [820,041],
  [Standard / translated occurrences],
  [658,823 / 161,233],
  [Unique headline texts],
  [565,911],
  [Calendar days with records],
  [2,267 of 2,284],
  [Oil headline–day pairs / daily mean],
  [354,449 / 155.19],
  [Gas headline–day pairs / daily mean],
  [252,209 / 110.42],
)
]

The archive contains a 17-day gap from June 15 through July 1, 2025. We
marked this interval as missing coverage. A gap in collection provides
no evidence that energy-related events ceased. The daily means in Table
2 use all 2,284 calendar days as the denominator.

== Article Description Enrichment
<article-description-enrichment>
We separately evaluated whether article descriptions could supplement
short headlines. We restricted GDELT Article List (GAL)
#cite(<gdeltgal>) matching to 2021–2025 and processed the data in
monthly BigQuery batches. Of 623,589 candidate occurrences, we
quarantined 14 after checking duplicate identifiers and consistency
between record dates and observation timestamps. Of the remaining
623,575 occurrences, 354,156 (56.79%) passed the strict description
filters. We tracked ambiguous matches separately to avoid assigning
uncertain descriptions to headlines.

This enrichment experiment used a subset of the archive. The gated
ablation study used headline embeddings and counts. Its results
therefore do not measure the contribution of article descriptions.

== Temporal Alignment and Feature Construction
<temporal-alignment-and-feature-construction>
Approximately 99.72% of selected FNSPID ticker timestamps fell at
midnight UTC. We treated these as date-level metadata. For the daily
benchmark, we assigned a date-only headline to the first trading session
strictly after its recorded date. This convention sacrifices some
timeliness to avoid assuming that a story was observable before the
market cutoff.

Let $d_i$ denote the recorded date of headline $i$, and let $s_t$ denote
the date of trading session $t$. The set of headlines first eligible at
session $t$ is

$ cal(H)_t eq brace.l i colon s_(t minus 1) lt.eq d_i lt s_t brace.r dot.basic quad quad lr((5)) $

For example, when Friday and Monday are consecutive sessions, Friday
through Sunday headlines first enter the Monday feature vector. The
next-session target is the return from Monday to Tuesday.

The daily mean benchmark uses the frozen CLIP ViT-L/14 text encoder
#cite(<radford2021>). For a nonempty set of eligible headlines, we
normalize each 768-dimensional projected text vector before averaging.
Denoting the projected embedding of headline $i$ by $bold(e)_i$, we
obtain

$ bold(z)_t eq 1 / lr(|cal(H)_t|) sum_(i in cal(H)_t)^() frac(bold(e)_i, parallel bold(e)_i parallel_2) dot.basic quad quad lr((6)) $

The daily mean implementation uses a zero vector for an empty set and
fits 20 principal components on each training partition. The fitted
transformation is then applied to later observations. Cosine
similarities to economic prompts provide a lower-dimensional alternative
to the principal components.

== Multi-Horizon Evaluation Sample
<multi-horizon-evaluation-sample>
The gated extension uses a separate cache of ranked daily CLIP features.
Each forecast uses calendar windows ending on the preceding day. We
aggregate daily vectors and log-transformed article and unique-title
counts over 7, 30, 90, 180, and 365 days. Each window requires
approximately 80% usable days. We fit four principal components per
window on eligible training data, yielding 20 semantic features. If
coverage is insufficient, the model retains the price-only forecast.

For each horizon, we retain common origins across the seven model
variants, beginning January 2, 2024, and require realized target
endpoints to fall no later than December 31, 2025. This yields 488, 484,
468, 426, 363, and 237 origins at horizons of 1, 5, 21, 63, 126, and 252
sessions. Each monthly fit uses only training outcomes observed before
its cutoff. Longer-horizon outcomes overlap substantially
#cite(<boudoukh2005>), so the effective number of independent
comparisons is much smaller than the row count.

= Methodology
<methodology>
== GeoEnergy Framework Overview
<geoenergy-framework-overview>
#figure([#image("figures/geoenergy_architecture.png")],
  caption: [
    GeoEnergy adaptive gated fusion architecture
  ]
)

#strong[Figure 2.] Overview of the proposed GeoEnergy architecture.
Historical commodity prices are transformed into multi-scale return and
volatility features to establish a numerical forecasting baseline. In
parallel, energy-related news headlines are tokenized and encoded using
the frozen CLIP-ViT-L/14 text tower, producing 768-dimensional semantic
representations. Textual embeddings and news-volume features are
aggregated across five temporal windows and transformed into a
30-dimensional feature representation. A residual regression model
estimates complementary forecast corrections, which are dynamically
weighted through a commodity- and horizon-specific adaptive gate
calibrated using historical forecasting errors. The weighted correction
is subsequently combined with the numerical baseline to generate the
final return forecast. The snowflake symbol denotes frozen model
parameters, and the dashed enclosure represents the adaptive residual
fusion module.

The numerical forecasting backbone provides a reference prediction
against which the incremental contribution of textual information is
estimated. Rather than restricting numerical training to periods with
available news coverage, GeoEnergy exploits the longer historical record
of commodity prices, reducing dependence on the comparatively limited
textual observation period.

Let
$cal(A) eq brace.l W T I comma B r e n t comma H e n r y H u b brace.r$
denote the set of energy commodities. For each commodity $a in cal(A)$,
the single-session logarithmic return is defined as

$ r_t^(lr((a))) eq log P_t^(lr((a))) minus log P_(t minus 1)^(lr((a))) dot.basic quad quad lr((7)) $

To characterize market dynamics across temporal resolutions, we
construct historical momentum and volatility descriptors. The cumulative
return over a trailing window of $w$ trading sessions is expressed as

$ M_(t comma w)^(lr((a))) eq sum_(j eq 0)^(w minus 1) r_(t minus j)^(lr((a))) dot.basic quad quad lr((8)) $

The corresponding sample volatility is estimated as

$ V_(t comma w)^(lr((a))) eq sqrt(frac(1, w minus 1) sum_(j eq 0)^(w minus 1) lr((r_(t minus j)^(lr((a))) minus r^(‾)_(t comma w)^(lr((a)))))^2) dot.basic quad quad lr((9)) $

Features derived from all three commodities are concatenated into a
joint numerical representation, enabling the forecasting backbone to
exploit cross-commodity dependencies.

#strong[Table 3.] Numerical feature configuration of the extended
GeoEnergy backbone.

#align(center)[#table(
  columns: 3,
  align: (col, row) => (left,left,left,).at(col),
  inset: 6pt,
  [Feature], [Trading-session windows], [Dimensions],
  [Cumulative returns],
  [5, 21, 60, 126, 252],
  [15],
  [Historical volatility],
  [21, 60, 252],
  [9],
  [#strong[Total]],
  [],
  [#strong[24]],
)
]

== Numerical Baseline and Regularized Forecasting
<numerical-baseline-and-regularized-forecasting>
Given the limited predictability of commodity returns and potential
multicollinearity among overlapping temporal features, we employ Ridge
regression #cite(<hoerl1970>). The regularized optimization objective is

$ bold(theta)_(a comma h)^ast.basic eq a r g m i n_(bold(theta)) lr([1 / N sum_(t in cal(D)_(t r a i n))^() lr((y_(t comma h)^(lr((a))) minus bold(theta)^top tilde(bold(X))_t))^2 plus lambda parallel bold(theta) parallel_2^2]) dot.basic quad quad lr((10)) $

Here, $tilde(bold(X))_t$ denotes standardized numerical features, $N$ is
the number of eligible training observations, and $lambda eq 4$ controls
regularization in the extended backbone (equivalent to alpha \= 4N in
scikit-learn). The model is fitted without an intercept. Standardization
statistics are estimated exclusively from the training partition.

The resulting price-only prediction is

$ hat(y)_(t comma h comma p r i c e)^(lr((a))) eq f_(bold(theta)_(a comma h)^ast.basic) lr((tilde(bold(X))_t)) dot.basic quad quad lr((11)) $

Separate estimators are constructed for each commodity and forecasting
horizon. During expanding-window estimation, training observations are
included only after their forecasting targets have matured. The
numerical backbone remains independent of textual feature availability,
establishing a fallback mechanism and enabling GeoEnergy to isolate the
incremental predictive contribution of news through residual learning.

== Frozen CLIP Text Representation
<frozen-clip-text-representation>
GeoEnergy uses the text tower of CLIP ViT-L/14 #cite(<radford2021>) as a
fixed semantic feature extractor. CLIP is pretrained through contrastive
image–text alignment; its text encoder is therefore not specifically
optimized for commodity market language. No image inputs, image encoder
inference, or task-specific fine-tuning are required in the proposed
forecasting system.

For a headline xᵢ, tokenization produces a sequence of subword tokens.
The text transformer combines token and positional embeddings, applies
contextual self-attention, and projects the end-of-text representation
into the shared embedding space. We denote the frozen text encoder and
its projection jointly by Eψ.

$bold(e)_i eq E_psi lr((T o k lr((x_i)))) in bb(R)^768 comma quad psi thin upright("fixed")$
(12)

The standard CLIP representation is normalized to unit Euclidean norm
before semantic comparison. The final forecasting experiments consume
cached, relevance-ranked daily CLIP representations rather than
repeatedly encoding headlines during model fitting. This separates
expensive representation extraction from the lightweight downstream
regression. The precise ranking and daily pooling implementation must be
documented from the cache-generation code; the final results archive
alone does not identify these operations.

== Multi-Scale Temporal Aggregation
<multi-scale-temporal-aggregation>
Daily news representations are aggregated over calendar windows of 7,
30, 90, 180 and 365 days. Oil-related news is shared by WTI and Brent,
whereas gas-related news is routed to Henry Hub. For a forecast origin
t, each window terminates on the preceding calendar day. Let U be the
set of usable news days in that window, and let dₛ denote the cached
daily embedding.

$bold(z)_(t comma w) eq 1 / lr(|U_(t comma w)|) sum_(s in U_(t comma w))^() bold(d)_s$
(13)

A complete calendar span and approximately 80% usable-day coverage are
required at each scale. Missing days are not interpreted as observed
zero-valued semantic vectors. Principal component analysis is fitted
separately for each scale on eligible historical training origins,
retaining four components per scale. This produces 20 semantic features.
PCA is a classical linear dimensionality-reduction method
#cite(<jolliffe2002>).

$bold(q)_t eq c o n c a t_(w in brace.l 7 comma 30 comma 90 comma 180 comma 365 brace.r) lr([W_w^top lr((bold(z)_(t comma w) minus bold(mu)_w))]) in bb(R)^20$
(14)

News intensity is represented independently using log-transformed
article and unique-title counts, averaged over the same usable calendar
days. This yields ten count features and permits a direct comparison
between semantic content and news volume.

$bold(c)_t eq c o n c a t_w lr([1 / lr(|U_(t comma w)|) sum_(s in U_(t comma w))^() log lr((1 plus bold(n)_s))]) in bb(R)^10$
(15)

$bold(Z)_t eq lr([bold(q)_t semi bold(c)_t]) in bb(R)^30$ (16)

The count pathway is retained as an explicit control rather than being
treated as evidence of semantic predictability.

== News-Conditioned Residual Learning
<news-conditioned-residual-learning>
Rather than replacing the full-history numerical estimator with a model
trained exclusively on the news-covered interval, GeoEnergy estimates a
correction to the numerical forecast. For a historical origin s, let bₛ
denote a price-only prediction generated using the historical
forecasting procedure. The residual target is the difference between the
realized return and that prediction.

$epsilon.alt_(s comma h)^(lr((a))) eq y_(s comma h)^(lr((a))) minus b_(s comma h)^(lr((a)))$
(17)

The correction model uses eligible historical residuals and the selected
numerical and news features. The ablation branches distinguish
price-only residual learning, explicit news counts, semantic embeddings
without explicit counts, and the combined news representation. Each
branch is fitted separately. The regression formulation below describes
the residual-learning objective; exact solver settings and the
construction of historical residual predictions require confirmation
against the final gated notebook.

$hat(g)_(a comma h) eq a r g min_g sum_(s in cal(T))^() lr((epsilon.alt_(s comma h)^(lr((a))) minus g lr((bold(X)_s comma bold(Z)_s))))^2 plus Omega lr((g))$
(18)

== Adaptive Gated Residual Fusion
<adaptive-gated-residual-fusion>
The magnitude of the news correction is controlled by a scalar gate
specific to commodity, forecasting horizon and monthly estimation
cutoff. Historical forecasting errors determine the calibration of the
gate. This constrains the correction rather than forcing the model to
use news equally across markets or horizons.

$hat(y)_(t comma h)^(lr((a))) eq b_(t comma h)^(lr((a))) plus alpha_(a comma h comma m) hat(g)_(a comma h) lr((bold(X)_t comma bold(Z)_t)) comma quad 0 lt.eq alpha_(a comma h comma m) lt.eq 1$
(19)

A zero gate recovers the numerical forecast, while a unit gate retains
the complete estimated correction. Intermediate values shrink the
correction. When eligible news features are unavailable, the
full-history price forecast provides the fallback. Gate weights are
correction coefficients, not measures of causal influence or percentages
of forecast variance explained by news. The exact calibration penalty
and optimization rule are not recoverable from the exported forecasts
and are intentionally not specified here.

== Multi-Horizon Forecasting
<multi-horizon-forecasting>
$cal(H) eq brace.l 1 comma 5 comma 21 comma 63 comma 126 comma 252 brace.r$
(20)

Separate models predict cumulative log returns directly at each horizon
in trading sessions. These correspond approximately to daily, weekly,
monthly, quarterly, semiannual and annual forecasts. Direct estimation
avoids recursively feeding predicted daily returns into longer-horizon
models. The matched evaluation uses horizon-specific common origins
across all seven variants for each commodity: 488, 484, 468, 426, 363
and 237 origins for horizons of 1, 5, 21, 63, 126 and 252 sessions,
respectively. Thus, comparisons among variants at a given horizon use
the same origins; sample sizes differ across horizons because longer
targets must have matured by archive closure.

== GeoEnergy Training Algorithm
<geoenergy-training-algorithm>
#strong[Algorithm 1.] Monthly expanding-window gated forecasting
(high-level procedure).

#quote(block: true)[
Input: historical prices, cached daily CLIP representations, news
counts, eligible forecast origins and horizons.

1. Construct numerical descriptors and direct forward-return targets.

2. For each horizon and monthly cutoff, retain historical training
origins whose target endpoints precede the cutoff.

3. Fit the full-history numerical baseline using eligible price
observations.

4. Construct trailing news windows; select news-eligible historical rows
and fit training-only PCA.

5. Construct historical residual targets and fit each residual branch on
eligible rows.

6. Calibrate commodity- and horizon-specific gate weights from
historical forecasting errors.

7. Predict the current monthly block; apply the gated correction where
available, otherwise retain the price baseline.
]

8. Store predictions, realized returns, target endpoints, gate weights
and training counts; aggregate evaluation metrics

= 6. Experimental Setup
<experimental-setup>
== 6.1. Evaluation protocol
<evaluation-protocol>
The final GeoEnergy V6.4 experiment evaluates cumulative log-return
forecasts for WTI, Brent and Henry Hub over 1, 5, 21, 63, 126 and 252
observed quote sessions. The numerical input consists of frozen
out-of-sample predictions from the V9 numerical expert. The
news-residual models are refitted monthly using an expanding historical
window; at each cutoff, only outcomes with target endpoints strictly
before the cutoff are eligible for fitting and calibration. CLIP
embeddings and coverage counts are aggregated over trailing 7-, 30-,
90-, 180- and 365-calendar-day windows ending on the previous calendar
day. PCA and scaling are fitted on eligible training observations only.
A missing or unavailable news correction returns the numerical forecast.

The exploratory evaluation uses forecast origins from January 2, 2024,
with realized target endpoints no later than December 31, 2025. The
number of common origins per commodity is 488, 484, 468, 426, 363 and
237 for the six respective horizons. Seven variants yield 126
model–commodity–horizon evaluations, comprising 7,398 matched
origin–target rows and 51,786 evaluated predictions. The full replay
archive contains 21,996 origin–commodity–horizon rows over 2021–2025,
including forecasts whose targets had not matured at archive closure.
The evaluation is retrospective and exploratory, not an untouched
prospective test.

== 6.2. Baselines and controls
<baselines-and-controls>
Table 4. Forecasting variants in the final V6.4 ablation.

#align(center)[#table(
  columns: 2,
  align: (col, row) => (left,left,).at(col),
  inset: 6pt,
  [#strong[Variant]], [#strong[Information / correction]],
  [Zero],
  [Zero cumulative log return],
  [Numerical (V9)],
  [Frozen out-of-sample numerical expert],
  [Gated price residual],
  [Numerical residual on news-eligible rows],
  [Gated counts],
  [Residual with explicit news-volume features],
  [Gated CLIP only],
  [Residual with CLIP semantics; no explicit counts],
  [Ungated news],
  [Combined semantic and volume correction, unit gate],
  [Gated news],
  [Combined correction, adaptively calibrated gate],
)
]

The course-prescribed next-day benchmark is a distinct experiment with
chronological train/validation/test partitions, five-session gaps,
expanding-window tuning, training-mean and zero-return controls, daily
CLIP PCA or prompt features, and shuffled-news controls. The extended
protocol does not substitute for that benchmark.

== 6.3. Evaluation metrics
<evaluation-metrics>
RMSE and relative RMSE reduction follow Equations (3) and (4), with the
frozen V9 forecast as the reference unless otherwise stated. MAE is a
complementary error measure. Directional accuracy (DA) and out-of-sample
R² against the training-mean forecast are defined for the course
benchmark; they are not asserted as measured V6.4 archive results.

$M A E eq 1 / N sum_(t eq 1)^N lr(|y_t minus hat(y)_t|)$ (21)

$D A eq 1 / N sum_(t eq 1)^N bold(1) lr([s i g n lr((y_t)) eq s i g n lr((hat(y)_t))])$
(22)

$R_(O O S)^2 eq 1 minus frac(sum_(t eq 1)^N lr((y_t minus hat(y)_t))^2, sum_(t eq 1)^N lr((y_t minus hat(y)_(t comma m e a n)))^2)$
(23)

The extended study reports pointwise 95% paired circular-block bootstrap
intervals for RMSE reduction, using 2,000 resamples and blocks of length
max(42, h). Intervals are omitted when fewer than two blocks are
available. Overlap, repeated exploration and multiple comparisons limit
inference.

= 7. Results and Discussion
<results-and-discussion>
== 7.1. Performance across forecasting horizons
<performance-across-forecasting-horizons>
Table 5. Log-return RMSE for the frozen numerical, CLIP-only and
combined-news forecasts. Each cell reports V9 / CLIP only / gated news.

#align(center)[#table(
  columns: 4,
  align: (col, row) => (left,left,left,left,).at(col),
  inset: 6pt,
  [#strong[Sessions]], [#strong[WTI]], [#strong[Brent]], [#strong[Henry
  Hub]],
  [1],
  [0.01885 / 0.01885 / 0.01885],
  [0.01825 / 0.01825 / 0.01825],
  [0.12559 / 0.12559 / 0.12559],
  [5],
  [0.04295 / 0.04295 / 0.04295],
  [0.04296 / 0.04296 / 0.04296],
  [0.16857 / 0.16860 / 0.16854],
  [21],
  [0.06510 / 0.06510 / 0.06510],
  [0.06654 / 0.06654 / 0.06655],
  [0.23914 / 0.23983 / 0.23870],
  [63],
  [0.09669 / 0.09380 / 0.09669],
  [0.08960 / 0.08621 / 0.08959],
  [0.34520 / 0.34520 / 0.34653],
  [126],
  [0.12258 / 0.11048 / 0.12001],
  [0.09992 / 0.08669 / 0.09639],
  [0.38705 / 0.38705 / 0.38705],
  [252],
  [0.19644 / 0.19644 / 0.19644],
  [0.18695 / 0.18695 / 0.18695],
  [0.39873 / 0.36330 / 0.35135],
)
]

Table 6. Relative RMSE reduction (%) against the frozen V9 numerical
baseline. Each cell reports CLIP only / gated news; positive values
indicate improvement.

#align(center)[#table(
  columns: 4,
  align: (col, row) => (left,left,left,left,).at(col),
  inset: 6pt,
  [#strong[Sessions]], [#strong[WTI]], [#strong[Brent]], [#strong[Henry
  Hub]],
  [1],
  [0.000 / 0.000],
  [0.000 / 0.000],
  [0.000 / 0.003],
  [5],
  [0.000 / 0.000],
  [-0.001 / -0.003],
  [-0.019 / 0.022],
  [21],
  [0.000 / 0.000],
  [0.000 / -0.006],
  [-0.290 / 0.181],
  [63],
  [2.991 / -0.001],
  [3.786 / 0.018],
  [0.000 / -0.384],
  [126],
  [9.870 / 2.095],
  [13.238 / 3.534],
  [0.000 / 0.000],
  [252],
  [0.000 / 0.000],
  [0.000 / 0.000],
  [8.887 / 11.882],
)
]

Displayed zeros include very small differences rounded to three
decimals; they do not necessarily imply identical predictions.

At one session, neither branch provides a practically meaningful
improvement for any commodity. Five- and 21-session gains relative to V9
are also small; Henry Hub’s combined-news branch improves 21-session
RMSE by 0.18%, whereas its CLIP-only branch does not. These results do
not establish incremental next-day predictability from CLIP.

The clearest oil improvements emerge at 63 and 126 sessions in the
CLIP-only branch. At 63 sessions, Brent and WTI gains are 3.79% and
2.99%; their pointwise 95% intervals are \[0.89%, 6.22%\] and \[−0.20%,
5.20%\], respectively. At 126 sessions, WTI and Brent gains are 9.87%
\[4.65%, 16.60%\] and 13.24% \[6.38%, 19.14%\]. The combined-news branch
produces smaller semiannual oil gains (2.10% and 3.53%), with intervals
spanning zero. Henry Hub is unchanged by both branches at 126 sessions.
The 126-session CLIP-only oil forecasts also achieve lower RMSE than the
zero-return comparator on these matched observations; that does not
establish prospective superiority.

== 7.2. Annual forecasting performance
<annual-forecasting-performance>
Table 7. Annual MAE and RMSE for the V9 numerical forecast and combined
gated-news model.

#align(center)[#table(
  columns: 5,
  align: (col, row) => (left,left,left,left,left,).at(col),
  inset: 6pt,
  [#strong[Commodity]], [#strong[V9 MAE]], [#strong[News MAE]],
  [#strong[V9 RMSE]], [#strong[News RMSE]],
  [WTI],
  [0.17743],
  [0.17743],
  [0.19644],
  [0.19644],
  [Brent],
  [0.16658],
  [0.16658],
  [0.18695],
  [0.18695],
  [Henry Hub],
  [0.31152],
  [0.27369],
  [0.39873],
  [0.35135],
)
]

At 252 sessions, the combined-news model reduces Henry Hub MAE from
0.31152 to 0.27369 and RMSE from 0.39873 to 0.35135 (11.88% reduction).
The annual oil forecasts are identical to the frozen V9 predictions
because their gates are zero; both annual oil forecasts remain worse
than the zero-return comparator. There are only 237 annual origins per
commodity, so an annual bootstrap interval is unavailable under the
stipulated minimum-block rule. The gains motivate investigation of
persistent news conditions, not a causal or independently validated
long-horizon advantage.

= 8. Ablation Studies
<ablation-studies>
== 8.1. Annual component analysis
<annual-component-analysis>
Table 8. Annual RMSE by model variant.

#align(center)[#table(
  columns: 4,
  align: (col, row) => (left,left,left,left,).at(col),
  inset: 6pt,
  [#strong[Model]], [#strong[WTI]], [#strong[Brent]], [#strong[Henry
  Hub]],
  [Zero],
  [0.18667],
  [0.18131],
  [0.59835],
  [Numerical (V9)],
  [0.19644],
  [0.18695],
  [0.39873],
  [Gated price residual],
  [0.19922],
  [0.18725],
  [0.38614],
  [Gated counts],
  [0.19516],
  [0.18709],
  [0.37090],
  [Gated CLIP only],
  [0.19644],
  [0.18695],
  [0.36330],
  [Ungated news],
  [0.20467],
  [0.19489],
  [0.32264],
  [Gated news],
  [0.19644],
  [0.18695],
  [0.35135],
)
]

At 252 sessions, the Henry Hub combined gate improves on the frozen V9
baseline, the numerical-residual branch, the counts-only branch and the
CLIP-only branch. However, the ungated combined correction has a lower
RMSE of 0.32264 than the gated combined correction (0.35135). For oil,
the combined and CLIP-only gates reproduce the numerical forecast. The
zero-return comparator achieves the lowest annual RMSE for WTI and
Brent. Adaptive fusion therefore does not uniformly outperform its
constituent models.

== 8.2. Semantic information beyond news volume
<semantic-information-beyond-news-volume>
Table 9. Relative RMSE reduction (%) of gated news against gated counts.

#align(center)[#table(
  columns: 4,
  align: (col, row) => (left,left,left,left,).at(col),
  inset: 6pt,
  [#strong[Sessions]], [#strong[WTI]], [#strong[Brent]], [#strong[Henry
  Hub]],
  [1],
  [0.000],
  [0.000],
  [0.002],
  [5],
  [0.000],
  [-0.003],
  [0.008],
  [21],
  [0.729],
  [0.704],
  [-0.236],
  [63],
  [-0.001],
  [0.018],
  [-0.884],
  [126],
  [2.095],
  [3.747],
  [0.000],
  [252],
  [-0.658],
  [0.078],
  [5.270],
)
]

At 21 sessions the combined model improves over the matched counts-only
comparator by 0.73% for WTI and 0.70% for Brent, with pointwise 95%
intervals \[0.18%, 1.51%\] and \[0.06%, 1.60%\], respectively. These
improvements do not imply a meaningful gain over the frozen numerical
baseline: the counts-only branch can itself increase error.

At 126 sessions, the comparable improvements are 2.10% for WTI and 3.75%
for Brent, with intervals that include zero. At 252 sessions the
combined model improves over counts alone for Henry Hub (5.27%), but not
consistently for oil (WTI −0.66%, Brent 0.08%). Annual intervals are
unavailable. Since each branch is retrained and recalibrated, these
comparisons are descriptive evidence of incremental semantic information
under specific configurations, rather than a causal isolation of
embedding content. A shuffled or delayed semantic control under the same
extended protocol is needed for a stronger conclusion.

== 8.3. Gate behavior
<gate-behavior>
Table 10. Annual gated-news correction weights by monthly forecast
block.

#align(center)[#table(
  columns: 4,
  align: (col, row) => (left,left,left,left,).at(col),
  inset: 6pt,
  [#strong[Month]], [#strong[WTI]], [#strong[Brent]], [#strong[Henry
  Hub]],
  [2024-01],
  [0.000],
  [0.000],
  [0.579],
  [2024-02],
  [0.000],
  [0.000],
  [0.537],
  [2024-03],
  [0.000],
  [0.000],
  [0.522],
  [2024-04],
  [0.000],
  [0.000],
  [0.535],
  [2024-05],
  [0.000],
  [0.000],
  [0.532],
  [2024-06],
  [0.000],
  [0.000],
  [0.492],
  [2024-07],
  [0.000],
  [0.000],
  [0.455],
  [2024-08],
  [0.000],
  [0.000],
  [0.444],
  [2024-09],
  [0.000],
  [0.000],
  [0.443],
  [2024-10],
  [0.000],
  [0.000],
  [0.440],
  [2024-11],
  [0.000],
  [0.000],
  [0.440],
  [2024-12],
  [0.000],
  [0.000],
  [0.443],
)
]

The annual combined-news gate is zero throughout 2024 for WTI and Brent.
Thus, the annual oil forecasts exactly recover the frozen numerical
baseline, rather than inheriting the gains reported under earlier
versions. Henry Hub retains a positive gate, declining from 0.579 in
January to 0.443 in December, with the annual CLIP-only gate also
remaining positive. At 126 sessions, the CLIP-only oil gates are
positive across the evaluated monthly blocks, whereas Henry Hub’s
CLIP-only and combined gates remain zero. A gate therefore controls the
amplitude of a historical residual correction; it does not identify
particular headlines as causal drivers. The superior annual ungated
result for Henry Hub demonstrates that historical calibration can be
imperfect under changing conditions.

== 8.4. Conditional performance on large realized moves
<conditional-performance-on-large-realized-moves>
To examine the course’s large-move hypothesis, a large outcome is
defined using the 75th percentile of absolute cumulative log returns
with target endpoints matured before 2024, separately for each commodity
and horizon. CLIP-only RMSE reduction is then computed within the
realized large and other outcome groups of the matched evaluation
period.

Table 11. CLIP-only gains relative to V9 for large and other realized
outcomes at selected horizons.

#align(center)[#table(
  columns: 6,
  align: (col, row) => (left,left,left,left,left,left,).at(col),
  inset: 6pt,
  [#strong[Commodity]], [#strong[Sessions]], [#strong[Large n]],
  [#strong[Large gain (%)]], [#strong[Other n]], [#strong[Other gain
  (%)]],
  [WTI],
  [1],
  [72],
  [0.00],
  [416],
  [0.00],
  [Brent],
  [1],
  [71],
  [0.00],
  [417],
  [0.00],
  [Henry Hub],
  [1],
  [168],
  [0.00],
  [320],
  [0.00],
  [WTI],
  [63],
  [29],
  [4.16],
  [397],
  [2.46],
  [Brent],
  [63],
  [23],
  [4.32],
  [403],
  [3.59],
  [Henry Hub],
  [63],
  [90],
  [0.00],
  [336],
  [0.00],
)
]

At 63 sessions, the CLIP-only oil gains are larger in the large-outcome
group (WTI 4.16%, Brent 4.32%) than among other outcomes (2.46%, 3.59%);
the subgroup counts are small, and Henry Hub shows no gain. One-session
differences remain negligible. Because the grouping uses realized future
outcomes and no subgroup uncertainty intervals are estimated, this is an
ex-post diagnostic, not a deployable forecasting rule or evidence of
causal news impact.

The results in Sections 6–8 are from the frozen V6.4 replay. Later
exploratory source-expansion checks did not establish consistent
improvements and are outside this protocol.

= Discussion and Limitations
<discussion-and-limitations>
#strong[Temporal dependence and retrospective selection.] Annual targets
from adjacent origins share most of their underlying trading sessions.
The 237 observations therefore cannot be interpreted as independent
annual outcomes. Moreover, the evaluation period was examined during
model development. Independent future periods and dependence-aware
uncertainty estimation are required before making significance or
state-of-the-art claims #cite(<diebold1995>) #cite(<kunsch1989>).

#strong[Representation and information availability.] CLIP is trained
for image–text alignment rather than financial event direction.
Semantically similar headlines can describe opposing supply or demand
shocks. Date-level news alignment is conservative but does not establish
the exact availability of every article or the point-in-time status of
historical price releases. News coverage and source duplication may also
influence the aggregated representation.

#strong[Benchmark scope.] The final multi-horizon replay is not
identical to the original next-day course benchmark. The latter requires
its own verified execution, including prompt features, shuffled
controls, chronological gaps and uncertainty estimates. Cross-paper
comparisons with CrudeBERT, FinBERT or other forecasting systems require
identical targets, data splits, information cutoffs and metrics; no such
superiority is established by the final archive.

Future work should prioritize a sealed forward evaluation, rolling or
block-bootstrap inference with explicit dependence assumptions, and
matched semantic controls. Event-aware representations that distinguish
supply expansion from contraction, demand shocks and inventory changes
may improve economic specificity. Additional point-in-time macroeconomic
data and chart-based visual features could be evaluated as separate
modalities, without attributing their contribution to the current
text-only CLIP encoder.

= Future Work
<future-work>
Future research will extend GeoEnergy toward a continuously updated
multimodal forecasting framework that integrates numerical market
observations, financial news, social media activity, visual
representations, and structured geopolitical intelligence.

#strong[Real-Time Data Acquisition.] An automated web-crawling
infrastructure will be investigated to retrieve daily energy news,
commodity price charts, market reports, and fundamental indicators from
sources such as Oilprice.com, EIA, TradingView, CME Group,
Investing.com, Reuters, OPEC, and the International Energy Agency
#cite(<eia>) #cite(<cme>) #cite(<oilprice>). Data acquisition will prioritize
official APIs, RSS feeds, and licensed interfaces, with point-in-time
alignment to prevent temporal information leakage.

#strong[Social Media Intelligence.] Future extensions will incorporate
information from X, Reddit, and Stocktwits to investigate the predictive
significance of posting frequency, abnormal media attention,
engagement-weighted sentiment, and event propagation. These signals may
provide complementary information regarding emerging geopolitical
developments and changing market expectations.

#strong[Large-Scale Financial Datasets.] A particularly promising
extension involves integrating RavenPack News Analytics through Wharton
Research Data Services (WRDS). The RavenPack Dow Jones Edition comprises
363.09 GiB of historical news analytics spanning January 2000 to
November 2026 #cite(<ravenpack>) #cite(<wrdsravenpack>). Its complementary RPA
1.0 Equities, Global Macro, Mapping Files, and RPNA 4.0 Legacy datasets
would facilitate entity-level sentiment analysis, event classification,
relevance estimation, and source credibility assessment. Additional
prospective datasets include Bloomberg, LSEG Machine Readable News,
Factiva, Common Crawl, GDELT Events, ACLED, ICE Market Data, CME
DataMine, Kpler, Vortexa, and ERA5. These resources were not
incorporated into the final experimental evaluation.

#strong[Visual and Multimodal Representation Learning.] While the
current implementation exclusively utilizes the frozen CLIP text tower,
subsequent investigations will explore the corresponding image encoder
for analyzing candlestick charts, commodity futures curves, inventory
graphs, satellite imagery, and energy infrastructure maps. Adaptive
fusion of textual, visual, numerical, and social media representations
would enable a broader assessment of complementary predictive signals.

#strong[Geopolitical Event Modeling.] Future work will investigate
temporal knowledge graphs and event-aware language models to represent
relationships between geopolitical actors, sanctions, production
decisions, transportation disruptions, and global energy supply chains
#cite(<caldara2022>). Domain-specific contrastive learning, momentum
encoders, hard-negative mining, and parameter-efficient fine-tuning
could further improve the distinction between semantically similar but
economically opposing events #cite(<he2020>) #cite(<hu2022>).

#strong[Generalization and Deployment.] The long-term objective is to
develop an autonomous energy intelligence platform capable of continuous
data ingestion, adaptive multimodal fusion, uncertainty estimation, and
forecasting across daily to annual horizons. Establishing its practical
reliability will require independent multi-year evaluation, rigorous
statistical significance testing, and comparisons against competitive
forecasting architectures, including attention-based models
#cite(<vaswani2017>).

These extensions constitute proposed research directions rather than
experimentally validated contributions. Commercial dataset access and
automated collection permissions remain to be established.

= Conclusion
<conclusion>
GeoEnergy investigates whether frozen CLIP headline representations add
predictive value through multi-scale aggregation and gated residual
fusion with a numerical forecasting backbone. In the retrospective V6.4
replay across WTI, Brent, and Henry Hub, next-session differences are
negligible. The CLIP-only branch improves WTI and Brent RMSE at selected
63- and 126-session horizons, with the largest reported reduction of
13.24% for Brent at 126 sessions. At the annual horizon, the combined
gate leaves oil forecasts equal to the frozen V9 baseline and reduces
Henry Hub RMSE by 11.88%; annual oil forecasts remain worse than the
zero-return comparator. These results are exploratory: the targets
overlap, the annual sample is limited, and the evaluation period was
examined during development. Independent temporal validation and matched
controls are needed before making broader claims. The evidence supports
a multi-horizon research framework, not causal attribution or
state-of-the-art predictability.

= Acknowledgments
<acknowledgments>
The author would like to thank Professor Giacinto Paolo Saggese and the
MSML610 teaching team at the University of Maryland, College Park, for
their academic guidance and constructive feedback throughout the
development of this project. The author also acknowledges the publicly
available datasets, pretrained models, and open-source software that
supported the implementation and experimental evaluation of GeoEnergy.

= Code and Data Availability
<code-and-data-availability>
The implementation of GeoEnergy, including data preprocessing, frozen
CLIP feature extraction, multi-scale temporal aggregation, numerical
forecasting, adaptive gated residual fusion, and experimental
evaluation, was developed as part of the MSML610 Advanced Machine
Learning course at the University of Maryland, College Park.

The framework utilizes publicly available historical commodity price
observations and large-scale news corpora, subject to their respective
licensing and distribution conditions. The associated project repository
provides the designated location for source code, implementation
documentation, experimental configurations, and reproducibility
instructions.

#strong[Project Repository:]
#link("https://github.com/gpsaggese/gpsaggese.github.io/tree/gp/class_project/msml610/Fall2026/projects/UmdTask853_MSML610_Fall2026_CLIP-ViT-Large-Patch14_Oil_and_Gas_Price_Prediction_From_News_Headlines")[GeoEnergy — GitHub]
