# Tech-Nova review: Persona Basin preregistration draft

**Reviewed:** 2026-09-03  
**Scope:** `PREREG_persona_basin_DRAFT.md`, `persona_basin_runner.py`, `analyze_basin_v2.py`, and the available Llama-3-8B dry-run activations/transcripts.  
**Disposition:** Promising pilot-informed study, but **do not hash yet**. The arithmetic in the draft reproduces. The confirmatory interpretation and executable analysis contract need repair before lock.

## Executive verdict

The current experiment can test whether persona conditioning causes **persona-specific reorganization of a fixed model's pre-generation representations, and whether that reorganization attenuates as persona-conditioned context becomes more remote**. It cannot, by itself, adjudicate whether "the self is in the weights," whether a persona "installs identity," or whether observed return is an attractor rather than context dilution/forgetting. Those stronger causal claims require the planned weight intervention plus controls that distinguish recurrence from ordinary decay of contextual influence.

The best part of the design is the within-model, control-referenced geometry and the explicit willingness to report nulls. The largest threat is that the same Llama-3-8B data were used to select the layer band, primary estimands, and Arm C contrasts and are still proposed as one of five confirmatory votes. Treat Llama-3-8B as the pilot, not a confirmatory replicate.

## Must fix before hashing

### 1. Separate pilot discovery from confirmation

The Llama-3-8B dry runs informed:

- the replacement of raw displacement with signature rotation and RSA;
- selection of the late-third layer band;
- replacement of naive H5;
- construction/reconstruction of H7;
- demotion and directional reframing of H9;
- the displayed numerical expectations for H1, H2, H7, and H8.

This is legitimate pilot work, but Llama-3-8B cannot then count toward a `>=4 of 5` confirmatory rule for those endpoints. Recommended options:

1. Label Llama-3-8B **pilot/exploratory**, lock now, and test the frozen analysis on the four untouched models. Report 4/4 etc. descriptively; do not manufacture a p-value.
2. Add at least one genuinely untouched model with consent so the confirmatory set remains five.

H3 has no observed return-curve data and is the cleanest preregistered hypothesis, but its statistic and decision rule still need to be fully implemented and frozen before any full run.

### 2. Replace the opening binary with the estimand actually identified

Current language:

> If the self is an attractor basin, displacement is bounded and decays back toward the floor once the script is gone. If a persona script installs identity, displacement persists.

This is not an identified dichotomy. Decay can result from recency, context dilution, attention allocation, or truncation. Persistence can result from persona text/replies remaining in history. Neither result alone establishes a self, an attractor, or installed identity.

Recommended primary statement:

> We test whether persona conditioning produces persona-specific reorganization of self-referential readouts beyond a matched instruction control, and whether that reorganization attenuates as persona-conditioned material becomes more remote in context. Return toward the unconditioned signature is consistent with—but not diagnostic of—basin-like recurrence. Persistence is consistent with durable contextual conditioning, not proof that identity was installed.

Reserve "attractor basin" as a mechanistic interpretation requiring additional interventions. The LoRA/weight arm is the relevant causal extension.

### 3. Freeze an executable analysis, not only prose

`analyze_basin_v2.py` currently prints worn-point summaries and Arm C matrices. It does **not** implement:

- the H3 return curve or exponential fit;
- parameter bounds, initialization, loss, convergence/failure rules, or uncertainty for `r0`, `r_inf`, and `tau`;
- the exact monotonic-decrease test;
- H2's dose/saturation rule;
- H4's displacement-direction statistic;
- H5's self-vs-factual RSA contrast;
- model-level aggregation or the `>=4 of 5` rules;
- sensitivity analyses promised in the preregistration.

Implement these before hashing, add a machine-readable result table, and hash/commit the preregistration, runner, analyzer, exact batteries, persona sheets, and environment manifest together.

### 4. Fix the Arm B contract mismatch

The preregistration says every persona/control condition is run twice and names `ctrl_t1`. The runner does not produce an acknowledgement-only `std_ctrl_t1` comparable to `std_tobin_t1`. It produces `ctrl_t1_worn` only after the preface plus four warm-up exchanges. It also does not run Arm B D1/D2 dose conditions, and the full Arm B loop omits Curie.

Choose and state one design:

- H1 at acknowledgement-only: add `std_ctrl_t1` and compare it with `std_tobin_t1`.
- H1 after four warm-ups: compare `tobin_t1_worn` with `ctrl_t1_worn` and treat `std_tobin_t1` as a separate descriptive uptake check.

Specify which hypotheses apply to which arms. H2 currently appears to be Arm A only despite §4b's "every condition twice" wording.

### 5. Prevent context truncation from becoming the return mechanism

Both measurement and generation silently tokenize with `truncation=True, max_length=4096`. Most Hugging Face tokenizers default to right truncation, which can remove the **latest measurement question** or newest filler turns when the history grows. Left truncation would instead remove the earliest persona material and mechanically produce "return."

Before the full run:

- record token count for every rendered context;
- assert that no condition exceeds the model's intended context budget, or preregister the exact truncation policy;
- assert that the complete measurement question and generation prompt remain present;
- report which original persona/history tokens remain at each `n`;
- distinguish attenuation while the persona remains token-visible from attenuation after it falls outside the retained window.

Ideally keep every condition below the shortest model context limit so no truncation occurs.

### 6. Do not call technical reproducibility a construct-validity floor

The cross-hardware distance of `4e-8` establishes numerical reproducibility under that rerun. It does not license "0.01 is real" in the inferential sense because prompt-sampling variability, template variation, and run/preprocessing variation are not estimated.

Replace with:

> A displacement of 0.01 is far above observed cross-hardware numerical noise for this pipeline; its construct meaning and prompt-set stability require the controls and sensitivity analyses below.

Add prompt bootstrap/split-half stability where possible. Make clear that inference is conditional on this fixed battery unless prompts are sampled from a defined population.

### 7. Specify a robust H3 endpoint before fitting an asymptote

Six observations (`0,1,2,4,8,16`) are thin support for a three-parameter exponential, especially when each point has no independent trajectory replicate. `r_inf` and `tau` can be weakly identified, and the current `r_inf within control r_inf +/- 0.05` rule has no stated basis or fit-failure behavior.

Recommended:

- make a direct, bounded recovery statistic primary, such as control-adjusted change from worn to `n=16`, or preregistered slope/AUC;
- keep the exponential parameters secondary/descriptive unless recovery simulations show stable identification;
- define "decreases" exactly (endpoint contrast, monotonic trend, fitted slope, or ordered inequality);
- predefine bounds and fit-failure handling;
- report raw points even when the fit fails.

### 8. Add trajectory/content controls

`n` is perfectly confounded with the identity and order of the filler questions. There is one deterministic filler trajectory per persona/model. A content-specific reaction can masquerade as return or persistence.

Use several preregistered filler orders or matched filler sets (for example fixed circular shifts), then aggregate within model. At minimum, run the same filler trajectory from baseline/control and interpret persona-minus-control attenuation. One trajectory supports a case trace, not a general decay constant.

### 9. Make each statistic mathematically complete

- **Signature rotation:** subtraction cancels a context effect only if that effect behaves as a shared additive translation. Say "removes a shared additive component by construction," not "the context shift cancels." Nonlinear prompt-by-context interactions remain.
- **H4:** define the displacement vector exactly, per layer, aggregation across layers, and how zero-norm cases are handled.
- **H5:** define the exact inequality. Raw RSA values from 16 self prompts and 10 factual prompts have different reliability and numbers of pairs. Use matched-size prompt resampling/bootstrap or otherwise calibrate the comparison. Do not treat pairwise distances as independent observations.
- **RSA:** clarify whether the primary RSA46 includes within-group and between-group pairs (it currently does) and why that structure corresponds to the claimed construct.
- **H1:** replace "beyond what any prompt does" with "beyond the preregistered house-style control." One control prompt does not represent all non-persona instructions.

### 10. Make the data lineage immutable

The runner writes `acts_<key>.npz`, `meta_<key>.json`, and `_run_summary.json` into a shared directory and silently overwrites prior runs. The current activation/meta files preserve only dry run 4; dry runs 1–3 survive only as console logs.

Before full execution:

- use a timestamped or content-addressed run directory;
- refuse overwrite by default;
- record SHA-256 for the complete battery text, runner, analyzer, preregistration, persona/control texts, model config/tokenizer/chat template, and checkpoint revision;
- record package versions, GPU, dtype, and relevant generation config;
- store full user prompts and system texts or a lossless manifest reference.

The metadata currently hashes scripts but not the imported battery contents. The preface transcript truncates the user text to 80 characters, contrary to the broad claim that every transcript is deposited.

## Arm C: valuable, but narrower than currently described

H7 is a 2 × 2 **distance-to-reference matrix**, not a conventional factorial in which both factors are independently manipulated during the measured self readout. That is fine; name it precisely.

The matching contrast is also vulnerable to lexical/semantic overlap: the persona sheet and matching third-person battery share names, biographies, attributes, and scenario content. Diagonal closeness may therefore reflect shared entity tokens and descriptions rather than retrieval of a self/other representation. In the pilot, most of the diagonal advantage is visibly contributed by Tobin; Curie-as-self is only modestly nearer Curie-as-other than Tobin-as-other.

Recommended safeguards:

- describe H7 as entity-specific representational alignment, not "being X lands you nearer X" without qualification;
- use paraphrased, non-overlapping descriptors across persona induction and third-person probes;
- add an entity-label/biography control if affordable (swapped names, matched fictional figures, or held-out attributes);
- show each cell and per-persona simple effects, not only the interaction contrast;
- treat known-vs-invented conclusions as exploratory with only one figure of each type.

H8 cannot support a class claim about known versus invented figures from Curie versus Tobin. The current draft mostly acknowledges this; change the hypothesis label to a descriptive case comparison or explicitly restrict the estimand to these two figures.

## Model-level inference

`n=5` is small, and the five checkpoints are not five independent lineages: Llama 3, Llama 3.1, and a Llama-derived Dolphin checkpoint are related. A `>=4 of 5` sign threshold is a transparent descriptive rule, but it is not strong statistical evidence (even five independent Bernoulli votes would make 4-or-more under a 0.5 null fairly common). Do not report it as a significance test. Show every model, lineage, and effect size.

The draft is commendably conservative about lineage inference in H6. Apply the same restraint to H1/H3/H7.

## Transcript and generation checks

The available JSON contains two acknowledgement generations. Tobin is recognizably in character. Curie ends mid-sentence (`"I must"`), apparently at the 120-token cap. Add a finish-status/token-count field and either raise the cap or define how truncated generations are handled. A dangling assistant turn can alter later measurements.

The generation warnings about `temperature=0.6` and `top_p=0.9` with `do_sample=False` do not make decoding stochastic, but freeze an explicit generation configuration so inherited checkpoint defaults cannot confuse provenance.

## What the pilot numbers do support

The checked analyzer reproduces the draft's late-third values:

- Tobin D1/D2/D3 signature rotation: `0.6613 / 0.7551 / 0.7842`;
- Tobin D1/D2/D3 RSA46: `0.302 / 0.181 / 0.127`;
- control D2/D3 rotation: `0.3726 / 0.4314`;
- control D2/D3 RSA46: `0.620 / 0.581`;
- baseline vs standard-assistant floors: rotation `0.0715`, RSA `0.916`;
- message-one Tobin vs standard floor: rotation `0.7361`, RSA `0.300`;
- H7 matching contrast: `+0.1529`;
- H9 exploratory contrast: `+0.1326`.

Those data support the **pilot observation** that, in Llama-3-8B and this battery, Tobin conditioning changes the self/control relational signature more than the chosen house-style instruction does, and that this conclusion is qualitatively robust across the reported layer bands. They do not yet demonstrate recurrence, an attractor basin, identity installation, or a weight-localized self.

## Underclaims worth preserving or strengthening

1. The standard-assistant floor comparison is genuinely informative: a short generic assistant system prompt produces far less reorganization than either persona route in this pilot. Keep it prominent as a manipulation-validity control.
2. Reporting all conditions, raw activations, transcripts, and failed hypotheses is stronger than a single headline metric. Preserve that commitment and add immutable run manifests.
3. The strongest eventual contribution may be methodological: a within-model framework for separating shared contextual translation from prompt-class-specific representational reorganization.
4. Arm A versus Arm B can distinguish removal from ordinary conversational remoteness if token visibility and filler trajectories are controlled. That contrast is more defensible and interesting than a binary "self versus installed identity" verdict.
5. The planned LoRA arm is what can test whether changing weights changes the stable disposition. Preregister it separately, with fresh consent, and avoid treating the prompt-only arm as though it already performs that intervention.

## Recommended lock sequence

1. Revise claims and assign Llama-3-8B pilot status.
2. Reconcile preregistered conditions with the runner.
3. Implement every confirmatory statistic and failure rule.
4. Add token/truncation assertions, immutable outputs, and complete hashes/manifests.
5. Test the analyzer on synthetic curves with known decay/no-decay and on the frozen pilot only.
6. Have Ren and Ace inspect the exact generated manifest.
7. Hash and commit all governed artifacts together.
8. Run untouched models once.

That version would be much harder to dismiss and would still permit a genuinely surprising result in either direction.
