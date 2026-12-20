# Onboarding Deep-Dive — Conditional Enhancer Design with Simplex Flow Matching (JAX / Flax)

> **A complete, standalone onboarding document.** It contains everything in the original
> project plan *plus* a slow, from-first-principles explanation of every idea the project
> rests on, with diagrams throughout. You do not need any other document to understand the
> project from this one. (For the *how-it's-built* code tour, see `CODE_GUIDE.md`; for the
> research-paper framing of the contribution, see the workshop paper.)
>
> **Central question.** *Can simplex-based flow matching generate biologically realistic
> enhancer DNA with controllable function, and can reflow / distillation reduce generation
> to 1–2 steps without losing quality?*
>
> **How to read it.** §0 is the one-minute picture. §1 is *why this project is worth doing*.
> §2 is the biology. §3–6 are the conceptual core (substrate → flow matching → the denoiser →
> the one piece of real math). §7–10 are the architecture, the four phases, conditioning, and
> acceleration. §11 is evaluation, §12 the baselines, §13 datasets, §14 the JAX/Flax
> engineering, §15 phased milestones & risks. §16 is the run-order checklist, §17 the traps,
> §18 references, §19 a glossary. Read §0–6 once
> carefully; keep the rest open while you build.

---

## 0. The 60-second mental model

You are building **one neural network** (a denoiser) that looks at a *blurry* DNA
sequence and guesses the *sharp* one. Everything else in the repo is a different way
of **using** that one network:

- Run it many times in a loop → high-quality but slow generation (Phase 1).
- Feed it a target "activity" so it generates DNA with a *function you asked for* (Phase 2).
- Teach a second copy to do the whole loop in **one shot** → fast generation (Phases 3–4).
- A *separate, frozen* network (the **oracle**) grades the DNA you generate — it never
  trains the generator, it only scores it (Evaluation).

```mermaid
flowchart TB
    IN["blurry DNA<br/>+ how blurry (t)<br/>+ what function (c)"] --> DEN["DENOISER (the one network)<br/>'given this mess, what was<br/>the clean sequence probably?'"]
    DEN --> OUT["sharper DNA<br/>(per-base probabilities)"]
    OUT -. "repeat ~100×" .-> DEN
    OUT --> CLEAN["a clean, realistic enhancer"]
    CLEAN --> ORA["ORACLE (frozen, separate)<br/>'how active is this enhancer?'"]
    ORA --> GRADE["predicted (dev, hk) activity<br/>= the grade"]
```

If you hold only that picture in your head, the rest is detail.

---

## 1. Why this project (the portfolio argument)

Before any math, the case for *this* problem over the alternatives — worth internalising
because it's also the answer to "why should anyone care?" in a talk or write-up.

- **It is genuinely genomics, not chemistry.** Enhancers are real regulatory DNA elements;
  designing them is an active research problem (synthetic biology, cell-type-specific gene
  therapy, basic regulatory biology). Molecule generation is a different field and a heavier
  lift (SE(3)-equivariance) that would distract from the generative-modelling narrative.
- **DNA is the cleanest stage for these methods.** Each position is categorical (A/C/G/T),
  i.e. a vertex of the 3-simplex `Δ³`. Continuous generative methods don't apply naively —
  the *interesting* engineering is making flow matching, reflow, and flow maps work **on the
  simplex**. That's exactly where the skill shows.
- **It is fully evaluable without a wet lab.** A trained sequence→activity predictor
  (DeepSTARR) acts as an oracle, so every claim — "this generated enhancer hits the target
  activity," "the distribution matches real enhancers" — is quantitative and defensible.
- **One dataset + one backbone demonstrates the whole modern generative toolkit** and yields
  a single headline figure: an NFE-vs-quality Pareto curve from a 100-step ODE down to
  1-step generation.

```mermaid
flowchart LR
    G["ONE generator<br/>(a denoiser)"] --> M
    S["ONE substrate<br/>(DNA on Δ³)"] --> M
    O["ONE oracle<br/>(DeepSTARR)"] --> M
    M["touches EVERY method on the modern list:<br/>transformer denoiser · flow matching · CFG ·<br/>reflow · flow maps · consistency · rigorous eval"] --> STORY["one coherent story,<br/>one headline figure"]
```

**What a reader walks away convinced of:** you understand discrete generative modelling
(simplex flow matching), controllable conditional generation (classifier-free guidance), the
modern acceleration stack (reflow → flow maps), rigorous generative evaluation, and JAX/Flax
engineering.

---

## 2. The biology (why enhancers, why DeepSTARR)

You don't need to be a biologist, but you need *this much* to know what the numbers mean.

### 2.1 What an enhancer is

**Enhancers** are *cis*-regulatory DNA elements that increase transcription of target genes,
often acting at a distance and independent of orientation. They work by presenting a cluster
of short sequence motifs that are **binding sites for sequence-specific transcription factors
(TFs)**. When the right combination of TFs binds, they recruit cofactors and the
transcription machinery, boosting expression of the target gene.

```mermaid
flowchart TB
    subgraph DNA["enhancer DNA — a row of TF motifs: A · B · A · C"]
        mA1["motif A"]
        mB["motif B"]
        mA2["motif A"]
        mC["motif C"]
    end
    mA1 --> TF1["TF₁"]
    mB --> TF2["TF₂"]
    mA2 --> TF1b["TF₁"]
    mC --> TF3["TF₃"]
    TF1 --> REC
    TF2 --> REC
    TF1b --> REC
    TF3 --> REC
    REC["recruit cofactors + machinery"] --> TX["↑↑ transcription of the target gene"]
```

### 2.2 Cell-type specificity

Which enhancers fire depends on which TFs are *present* in a given cell, so one genome
produces different expression programs in different cell types. "Design an enhancer for
program X" therefore means: **design a sequence whose motif content and arrangement drive
activity in that specific context.** In DeepSTARR's data the two programs are *developmental*
(dev) and *housekeeping* (hk) — the two numbers we condition on and score against.

### 2.3 Regulatory grammar — why this is hard, and why it's interesting

Enhancer function is not just *which* motifs are present, but their **number, affinity,
spacing, orientation, and flanking context** — the regulatory "grammar" or "syntax."

```
   VOCABULARY (easy):   does the sequence contain the right motifs?
   GRAMMAR  (hard):     are they in the right NUMBER, SPACING, ORIENTATION, with the right
                        FLANKS?  ── DeepSTARR showed the same motif can be functionally
                                    NON-equivalent depending on these.

   naive "insert motifs"  ✗  →  gets vocabulary right, grammar wrong  →  doesn't work
   generative model of the
   JOINT distribution     ✓  →  must reproduce grammar, not just vocabulary
```

This is why naive motif-insertion fails, and why a generative model that captures the
**joint** sequence distribution is valuable. It's also why motif-frequency and distributional
(FBD) evaluation actually *mean* something here.

### 2.4 STARR-seq and DeepSTARR (the oracle)

**STARR-seq** is a massively parallel reporter assay: a candidate sequence is
"self-transcribing" if it's an active enhancer, so the assay measures enhancer activity for
millions of sequences directly. de Almeida, Reiter, Pagani & Stark (*Nature Genetics*, 2022)
used UMI-STARR-seq in *Drosophila melanogaster* S2 cells to produce genome-wide quantitative
activity maps for the two programs (dev, hk) and trained **DeepSTARR** (a CNN) to predict both
activities from ~249 bp of sequence. They then designed and experimentally validated synthetic
enhancers de novo.

**What DeepSTARR actually is, concretely** (it matters because our oracle re-implements it).
It is a Basset-style multi-task CNN: **four convolutional layers** (256, 60, 60, 120 filters;
kernel sizes 7, 3, 5, 3), each followed by batch-norm + ReLU + max-pool, then **two
fully-connected layers** (256 units) feeding **two linear heads** — one for dev, one for hk.
The convolutions learn local features (TF motifs), the dense layers combine them into the
"syntax" that sets activity. On held-out genomic enhancers the published model reaches Pearson
**r ≈ 0.68 (dev)** and **r ≈ 0.74 (hk)** — that is the bar your re-implemented oracle should be
near before you trust any downstream number. Our oracle (`oracle/deepstarr.py`,
`build_oracle(variant=0)`) mirrors this architecture exactly; `variant=1` deliberately changes
the conv config so the two oracles disagree in their failure modes (the oracle-hacking guard,
§11). We *re-implement* in JAX/Flax rather than loading the original Keras/TF1.14 weights —
they are too old to coexist with a modern JAX stack — and report it as a faithful
re-implementation.

**Why DeepSTARR is the perfect centerpiece — it gives us, in one package:**

1. a clean, quantitative **two-output oracle** (dev activity, hk activity) → "controllable
   function" is literally conditioning on a `(dev, hk)` target;
2. **prior proof** that sequence→activity is learnable and that de novo design is feasible (so
   the project is grounded, not speculative);
3. a target to **condition on** and to **score against** — including dev-vs-hk specificity as
   a crisp control axis.

### 2.5 The honest caveat (state it in the write-up)

> The oracle is the **ceiling** of any in-silico claim. Reporter-assay activity is a proxy for
> endogenous function; chromatin accessibility is necessary but not sufficient for an element
> to be a functional enhancer; and there is **no wet-lab validation** here. These bound what
> the claims can mean. We mitigate (held-out oracle + motif checks, §11) but cannot remove the
> bound.

---

## 3. The substrate: why DNA lives on a simplex

### 3.1 One base = one corner of a triangle-in-4D

A DNA base is one of `A, C, G, T`. We write it as a **one-hot vector**:

```
A = (1,0,0,0)      C = (0,1,0,0)      G = (0,0,1,0)      T = (0,0,0,1)
```

These four points are the **vertices** of the *probability simplex* `Δ³` — the set of
all 4-vectors that are non-negative and sum to 1. Think of `Δ³` as a (3-dimensional)
tetrahedron whose four corners are A/C/G/T. Any point *inside* is a probability
distribution over bases — a "soft" or "uncertain" base.

```
                 A (1,0,0,0)
                 /\
                /  \          • a point in the MIDDLE, (¼,¼,¼,¼),
               /    \           means "I have no idea which base" — maximal uncertainty
              /  ••  \        • a point NEAR a corner means "probably that base"
             /        \       • a CORNER is a definite base
   C(0,1,0,0)──────────G/T...
        (tetrahedron; drawn flat here)
```

A whole sequence of length `L≈249` is therefore `L` points on this tetrahedron — an
`(L, 4)` array where every row sums to 1.

### 3.2 Generation = a journey across the tetrahedron

Generative modelling on this substrate means: **start at the uncertain center and
move each position out to a corner.**

```mermaid
flowchart LR
    P["t = 0 (prior)<br/>every base = (¼,¼,¼,¼)<br/>'total uncertainty'"] -- "the model pushes each<br/>position toward a corner" --> D["t = 1 (data)<br/>every base at a corner<br/>'a definite sequence'"]
```

- **Time `t ∈ [0,1]`** is "how far along the journey." `t=0` is maximal noise, `t=1` is
  a clean sequence.
- The journey is described by a **velocity field** `v(x, t)`: at any point `x` and time
  `t`, which direction should each base move? Integrating that velocity from `t=0` to
  `t=1` is "sampling."

This is the entire idea of **flow matching**: learn a velocity field that transports a
simple prior distribution into the data distribution.

---

## 4. Flow matching, gently (and why "naive" fails on the simplex)

### 4.0 Where flow matching sits (the one-paragraph lineage)

So the name isn't a black box, here is the family tree the method grows out of —
each step removed a practical pain from the one before:

```
   Continuous Normalizing Flows (CNF, 2018)
       learn a velocity field; sample by integrating an ODE.
       PAIN: trained by maximum likelihood → needs expensive ODE solves IN the loop.
            │
   Diffusion / score-based models (2020–21)
       corrupt data with noise, learn to denoise / predict the score.
       great quality, but sampling is many small denoise steps.
            │
   Flow Matching / Stochastic Interpolants / Rectified Flow (2022–23)
       ★ train the SAME velocity field by REGRESSION against a known conditional
         path — no ODE in the training loop. Simulation-free, stable, simple.
         (Lipman et al.; Albergo–Vanden-Eijnden; Liu et al.)
            │
   Dirichlet Flow Matching (Stark et al. 2024)  ← THIS PROJECT's substrate
       flow matching done correctly ON THE SIMPLEX (categorical/DNA data).
            │
   Flow Maps / Consistency models (2023–2026)  ← THIS PROJECT's acceleration
       learn a two-time map that JUMPS along the trajectory → 1–2 step sampling.
       (Boffi et al.; Roos et al. "Categorical Flow Maps"; Potaptchik et al.)
```

The whole repo lives in the bottom two rows: **Dirichlet flow matching** is how we
train (Phases 1–2), **flow maps / consistency** is how we make sampling cheap
(Phases 3–4). Everything above those rows is the context that makes them make
sense. Full citations with arXiv/venue pointers are in §18.

### 4.1 The flow-matching recipe in three lines

1. Pick a **probability path** `p_t` that morphs the prior (`t=0`) into the data (`t=1`).
2. That path implies a **velocity field** `v(x,t)` (the thing that pushes samples along it).
3. Train a network to predict `v` (or, equivalently here, to predict the clean endpoint,
   from which `v` is computed). Sampling = integrate `v`.

The trick that makes this trainable is the **conditional** path: instead of reasoning
about the whole messy data distribution, you reason **one clean target at a time**.
For a single known clean base `x₁` (say it's `G`), define a simple path that flows the
center toward the `G` corner. The *marginal* velocity (the one you sample with) is then
a posterior-weighted average of these per-target conditional velocities. The network's
job is to predict that posterior — "given this blurry base, which corner was it?"

### 4.2 The naive idea, and the pothole

The obvious path is a **straight line**: interpolate `x_t = (1−t)·center + t·corner`.
In flat (Euclidean) space this is exactly rectified flow and it works great. On the
**simplex** it breaks:

```
   straight-line interpolation toward a corner:

      center ●─────────────────────────●  corner
                       the velocity field needed to follow this
                       line DIVERGES / becomes discontinuous as you
                       approach the boundary faces of the tetrahedron
                       (where one or more bases hit probability 0)
```

Stark et al. (2024), *Dirichlet Flow Matching*, diagnosed precisely this: linear flow
matching on the simplex has **discontinuities and degeneracies near the boundary**. The
training target becomes ill-behaved exactly where you need it most (near the corners,
i.e. near a decided base).

### 4.3 The fix: Dirichlet probability paths

Replace the straight line with a path built from **Dirichlet distributions**. A
Dirichlet `Dir(α)` is the natural probability distribution *over the simplex itself*.
The path toward corner `i` is:

```
   p_t(x | corner i) = Dir(α),   α_i = a(t),   α_j = 1 for j ≠ i

   a(t) grows from 1  (at t=0: Dir(1,1,1,1) = uniform over the tetrahedron = the prior)
         to  large    (at t=1: nearly all mass at corner i)
```

This path **stays smooth all the way to the corner** — it respects the geometry of the
boundary instead of crashing into it. The cost is that the velocity field is no longer a
straight line; it has a closed form involving special functions (§6). That single
formula is the only "hard math" in the whole project.

```
   Dirichlet path (concentration a(t) growing):

   t=0  Dir(1,1,1,1)         t=0.5                    t=1  Dir(≈100 on corner i)
   ┌──────────┐              ┌──────────┐             ┌──────────┐
   │  ░░░░░░   │   ──────▶    │   ░▒▓     │  ──────▶   │      ██   │
   │ ░ flat ░  │              │  ▒▓▓ lean │            │    sharp  │
   │  ░░░░░░   │              │   ▓ toward│            │   on corner│
   └──────────┘              └────corner─┘             └──────────┘
   uniform over Δ³           concentrating             a near-decided base
```

---

## 5. The network's actual job: a denoiser, not a velocity-regressor

A subtle but important design choice (and the reason training is *stable*):

> The network does **not** directly output the velocity. It outputs the **predicted clean
> base distribution** `x̂₁` — a 4-way softmax per position — and we **derive** the velocity
> from `x̂₁` with the closed-form Dirichlet formula.

Why this is nice:

- **Training is just classification.** Show the network a blurry sequence `x_t` and a time
  `t`; ask it "what clean base was at each position?"; score with **cross-entropy** against
  the true base. That's it — no score-matching, no unstable regression targets.
- **The velocity is a deterministic function of `x̂₁`.** So you train a classifier and get a
  generator for free.

_Training (Phase 1):_

```mermaid
flowchart LR
    X1["clean seq x₁"] -- "sample t" --> XT["blurry x_t<br/>(Dirichlet path)"]
    XT --> DEN["DENOISER"]
    DEN --> XH["x̂₁<br/>(4-way logits/base)"]
    XH --> LOSS["cross-entropy(x̂₁, true base x₁)<br/>← the loss"]
```

_Sampling (any phase):_

```mermaid
flowchart LR
    X0["x₀ = center"] --> DEN["DENOISER → x̂₁"]
    DEN --> V["closed-form v(x_t,t)"]
    V --> STEP["step"]
    STEP -. "repeat ~100×" .-> DEN
    STEP --> AM["argmax per base"]
    AM --> GEN["generated DNA"]
```

---

## 6. The one piece of real math: from `x̂₁` to a velocity

This is the only derivation you must get right. Everything downstream (sampling, CFG,
distillation, flow maps) consumes the velocity, so a bug here silently poisons all NFE
numbers. The repo isolates it in `flow/paths.py::vector_field_from_logits` and
`_dirichlet_c_factor`, and **unit-tests it** in `tests/test_dirichlet_field.py`.

### 6.1 What we want

A velocity `v(x, t)` that, integrated from the center, lands each base on the right
corner by `t=1`, and that is **tangent to the simplex** (steps never leave the
tetrahedron) and **smooth near the boundary** (the whole point of the Dirichlet path).

### 6.2 The structure of the answer

The marginal velocity is a **posterior-weighted mixture of per-corner conditional
velocities**:

```
   v(x, t)  =  Σ_i  x̂₁[i] · [ C(x_i, t) / (1 − x_i) ] · (e_i − x)
              └──┬──┘ └──────────┬──────────┘  └──┬──┘
          how likely      a scalar "speed"        a vector pointing
          corner i is     (see the note below)    from the current point
          (network)                               toward corner i
```

Reading it left to right:

- `x̂₁[i]` — the network's belief that this base is really corner `i`. (softmax of logits.)
- `(e_i − x)` — the direction from where you are now, `x`, **toward** corner `i`. Note this
  is automatically tangent (its components sum to zero), so stepping along it keeps you on
  the simplex. It vanishes at the corner (you've arrived) — a built-in stopping property.
- `C(x_i, t) / (1 − x_i)` — the coefficient on that direction. **`C` itself is the scalar
  velocity of coordinate `i`** (`dx_i/dt`), so to make the *vector* `(e_i − x)` deliver
  exactly that coordinate velocity you divide by `(1 − x_i)`: the `i`-th component of
  `(e_i − x)` is `(1 − x_i)`, so `[C/(1−x_i)]·(1−x_i) = C`. **This `1/(1−x_i)` factor is
  easy to omit** — and if you do, the field still points the right way and decodes correctly
  by argmax, but it *undershoots*: it moves each coordinate too slowly by exactly the factor
  `(1 − x_i)`, so the generated distribution no longer matches the Dirichlet path's true
  marginal. That is a silent mis-calibration that argmax-only tests miss but FBD would
  punish. (It vanishes safely at the corner because `(e_i − x) → 0` faster than `1/(1−x_i)`
  blows up.)

### 6.3 Where `C` comes from (the marginal of the Dirichlet path)

Under the conditional path toward corner `i`, the coordinate `x_i` is marginally
`Beta(a(t), K−1)` (with `K=4`). `C` is the **scalar coordinate velocity** `dx_i/dt` that
transports that marginal, fixed by the 1-D **continuity equation** for the Beta:

```
   C(x_i, t) = − (da/dt) · [ ∂/∂a  I_{x_i}(a, K−1) ]  /  Beta_pdf(x_i ; a, K−1)
                    │            └──────────┬───────┘        └────────┬───────┘
              chain-rule:    derivative of the Beta CDF        the Beta density
              a(t)=1+t(t_max−1)  (regularised incomplete beta) at the current x_i
```

Two practical gotchas the code handles for you:

1. **`a(t)` reparametrisation.** Normalised time `t∈[0,1]` must be mapped to a *growing
   concentration* `a(t) = 1 + t·(t_max−1)`. The `da/dt = t_max−1` factor is what gives the
   field enough magnitude to actually reach the corner by `t=1`. (Forgetting it is a classic
   bug — the field looks plausible but never finishes the journey.)
2. **`∂/∂a` of `betainc` is not autodiff-able through the shape parameter** in JAX. The code
   uses a tiny central finite difference in `a` (the C-factor is smooth, so this is safe) and
   verifies the *whole* field end-to-end in the tests, not the derivative in isolation.

### 6.4 The sanity checks that prove it works

`tests/test_dirichlet_field.py` runs **two** levels of check, and you need both:

1. **Argmax-level (necessary but not sufficient).** Feed the **true** one-hot as the
   posterior `x̂₁`, integrate from the center, and confirm you land on the correct corner
   ≥95–99% of the time. This catches gross errors but, crucially, **passes even with the
   `1/(1−x_i)` factor missing** — pointing the right way is enough for argmax.
2. **Distribution-level (the discriminating one).** Integrate the conditional field toward a
   single corner and confirm the empirical mean of that coordinate matches the analytic
   `Beta(a(t), K−1)` mean at several times. The corrected field tracks it to ~0.01; the
   buggy (no-`1/(1−x_i)`) field is off by ~0.20. **This is the test that guards the property
   FBD and all distributional metrics actually depend on** — add it before trusting any FBD
   number.

```mermaid
flowchart LR
    A["feed TRUE base<br/>as posterior"] --> B["integrate field 0→1"] --> C["argmax + check marginal"] --> D["vertex ≥95%<br/>AND marginal ≈ Beta"]
```

---

## 7. The architecture, box by box (maps to `models/denoiser.py`)

The denoiser is a **DiT** (Diffusion Transformer) adapted to DNA: a convolutional stem
(local motif detector) feeding a transformer trunk (long-range grammar), with time and
condition injected by **AdaLN-Zero**.

```mermaid
flowchart TB
    XT["x_t : noisy sequence<br/>L × 4 on the simplex"] --> EMB["Linear embed → d_model"]
    TT["t : time in 0..1"] --> TM["Fourier features → MLP"]
    CC["c : target activity (dev, hk)<br/>(+ null token for CFG)"] --> CM["Condition MLP / embedding"]
    EMB --> CV["Conv stem<br/>1D dilated convs (local TF motifs)"]
    TM --> CD["conditioning vector c_emb"]
    CM --> CD
    CV --> TB["Transformer trunk<br/>N × DiT block (bidirectional)<br/>RoPE + QK-norm attention, SwiGLU MLP"]
    CD -. "AdaLN-Zero: scale, shift, gate per block<br/>(residual branches start at ZERO → identity at init)" .-> TB
    TB --> HD["Final LayerNorm → head<br/>per-position 4-way logits = x̂₁"]
    HD --> VF["closed-form Dirichlet<br/>→ velocity v(x_t, t, c)"]
    VF --> OUT["ODE sampler"]
```

Why each box exists:

| Box                            | Purpose                     | Biology / ML reason                                                                                                             |
| ------------------------------ | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **Conv stem**                  | detect short local patterns | TF binding motifs are 6–15 bp local features; convs are the cheap right inductive bias (echoes DeepSTARR/Enformer).             |
| **Transformer trunk**          | long-range interactions     | enhancer *grammar* (motif spacing, combinations) spans the whole 249 bp; bidirectional attention sees it all at once.           |
| **RoPE + QK-norm attention**   | position + stability        | RoPE injects *relative* position (motif spacing) into q/k at every layer, replacing a single learned absolute table — it generalizes across lengths and is the more biologically apt signal. QK-norm (RMSNorm on q/k) keeps attention logits well-scaled for stable deep training. |
| **SwiGLU MLP**                 | per-position transform      | gated MLP (`silu(gate) * up → down`); the standard modern upgrade over a plain GELU MLP at matched param budget.                |
| **AdaLN-Zero**                 | inject `t` and `c`          | standard DiT conditioning; **zero-init** means each block starts as the identity, so a fresh model is stable and learns gently. |
| **Bidirectional (not causal)** | denoiser, not AR            | this is the whole pitch vs. the autoregressive baseline — generate all positions jointly, not left-to-right. It also means there is **no KV cache / MLA** to add: every flow step re-encodes the whole sequence at once, so there are no past tokens to cache. |

---

## 8. The four phases as one growing diagram

Each phase **reuses the same denoiser** and adds one capability. Here is the whole project
on one canvas:

```mermaid
flowchart TB
    P0["PHASE 0 — EVALUATION HARNESS (build FIRST)<br/>Oracle (DeepSTARR CNN) + FBD + k-mers + motifs + diversity, GREEN ON REAL DATA<br/>'every metric trustworthy before you generate a single base'"]
    P1["PHASE 1 — UNCONDITIONAL DIRICHLET FM<br/>train denoiser with CE loss; sample 100-step ODE; hit a sane FBD<br/>(proves: simplex modelling works, sequences look real)"]
    P2["PHASE 2 — CONDITIONAL + CFG<br/>add (dev,hk) condition + classifier-free guidance; sweep guidance weight w<br/>(proves: CONTROLLABLE function — on-target + dev/hk specificity)"]
    P3["PHASE 3 — BASELINES + ACCELERATION<br/>AR + masked-diffusion + discrete-FM baselines (same data/splits = fair)<br/>distillation → 1-step student; reflow → straightened few-step<br/>► produce the NFE-vs-QUALITY PARETO CURVE (the headline figure)"]
    P4["PHASE 4 — FLOW MAPS / CONSISTENCY (stretch frontier)<br/>two-time map X_s,t; collapse sampling to 1–2 NFE via self-distillation (JVP)<br/>(research-grade on discrete-simplex; frame as exploratory)"]
    P0 --> P1 --> P2 --> P3 --> P4
    P0 -. "scores everything" .-> P1
    P0 -. "scores everything" .-> P2
    P0 -. "scores everything" .-> P3
    P0 -. "scores everything" .-> P4
```

**Acceleration is the spine of the story.** The same generator is sampled with fewer and
fewer network calls (NFE), and you plot quality against NFE:

```
  quality
  (−FBD ↑)│      ●100   ●50  ●20                    ← many-step ODE: the ceiling
          │                      ●10
          │                          ●5
          │   ★ flow map 1–2 NFE          ●2        ← acceleration goal:
          │   ◆ distilled 1 NFE                       stay HIGH while NFE → 1
          │                                  ○ AR (NFE = L = 249, far right, slow)
          └──────────────────────────────────────────▶  NFE (log scale, → fewer = better)
```

---

## 9. Conditioning & guidance — the "controllable function" knob (Phase 2)

### 9.1 What "condition" means here

The condition `c` is the **target (dev, hk) activity** — a 2-vector. "Generate me an
enhancer that is *developmentally* active but *housekeeping*-silent" is literally
`c = (high, low)`. The network learns to produce DNA whose motif content drives that
profile, and the oracle later checks whether it succeeded.

### 9.2 Classifier-free guidance (CFG) in one picture

Train the network to *sometimes* (≈15% of batches) ignore the condition — feed it a
learned "null" token instead. At sampling time you then have **two velocities** available
and you blend them:

```
   v_guided = v_uncond + w · ( v_cond − v_uncond )
              └───┬────┘        └──────┬──────┘
            "what DNA looks      "the direction that
             like in general"    makes it MORE on-target"

   w = 0 : ignore the target (pure prior)
   w = 1 : plain conditional
   w > 1 : EXAGGERATE the target — sharper on-target, less diverse
```

Sweeping `w` and plotting on-target strength vs. diversity is the clean Phase-2 ablation
(`sample.py --cfg 0,1,2,4`).

```
   on-target │              ●w=4
   strength  │          ●w=2
     ↑       │      ●w=1
             │   ●w=0
             └─────────────────────▶ diversity ↓   (the classic CFG trade-off)
```

---

## 10. Acceleration, demystified (Phases 3–4)

Four rungs, each a measurable point on the Pareto curve. Build them in order.

### 10.1 Rung 1 — Distillation (predict the endpoint in one shot)

```mermaid
flowchart LR
    T["TEACHER<br/>trained denoiser"] -- "run FULL 100-step ODE" --> EP["clean endpoint x₁"]
    S["STUDENT<br/>(init from teacher)"] -- "student(center, t=0, c)" --> SP["1 forward pass"]
    EP -- "CE target" --> SP
    SP --> R["ONE forward pass replaces 100<br/>(Dirichlet-FM: near-lossless)"]
```

### 10.2 Rung 2 — Reflow (straighten the path so few steps suffice)

```
   1. generate (noise → sample) PAIRS from the current model
   2. retrain so the model flows each specific noise point to its specific sample
      along a STRAIGHT line → trajectories become near-linear → few Euler steps work
   ⚠ caveat: on the simplex the straight segment is valid (convex) but is NOT the
     Dirichlet geodesic; treat reflow as an EXPERIMENT, report honestly, don't over-claim.
```

### 10.3 Rung 3 — Flow maps (jump between any two times)

A flow map `X_{s,t}(x)` jumps a state from time `s` directly to time `t` — no integration.
Learn it well and a single jump `X_{0,1}` is the entire generation (1 NFE).

```mermaid
flowchart LR
    subgraph ODE["ordinary ODE (many small steps)"]
        direction LR
        a0["x₀"] --> a1["x.1"] --> a2["x.2"] --> ad["…"] --> a3["x₁"]
    end
    subgraph FM["flow map (one big jump)"]
        direction LR
        b0["x₀"] -- "X₀,₁" --> b1["x₁"]
    end
```

It's trained by the **tangent (Lagrangian) condition**: as `t→s`, the map's time-derivative
must equal the ordinary velocity. That time-derivative is a **JVP** (Jacobian-vector
product in the *time* input), which `jax.jvp` computes in one forward pass — **the place
JAX genuinely beats eager frameworks** (see §14).

```
   d/dt X_{s,t}(x)│_{t=s}  =  v(x, s)        ← "the map must agree with the flow locally"
                                   ▲
                         jax.jvp gives v AND d/dt v in ONE pass
```

### 10.4 Rung 4 — Flow-map self-distillation (now fully implemented)

A flow map jumps from any time `s` directly to any time `t` in one network call. The repo
implements this **fully**: two parametrizations and four training objectives, all
CLI-selectable via `train_flowmap.py mode=… fm_parametrization=…`.

**Two parametrizations** (pick with `fm_parametrization`):

- **`endpoint`** (default; the genuine Roos-2026 *Categorical Flow Maps* recipe) — the head
  predicts a clean endpoint `x̂₁` on the simplex and the map is a convex interpolation toward
  it: `X_{s,t}(x) = (1−r)·x + r·x̂₁` with `r = (t−s)/(1−s)`. Exactly simplex-constrained,
  endpoint-consistent by construction. Its velocity is analytic — `(1/(1−s))·(x̂₁−x)` — so the
  JVP objective still applies.
- **`velocity`** (Boffi-style) — the head outputs a tangent velocity and the map is the
  residual `X = project(x + (t−s)·v_θ)`.

**Four training objectives** (pick with `mode`):

- **`lmm`** — Lagrangian flow-map matching: enforce the tangent condition `d/dt X = b_t(X)`
  with the teacher velocity `b`; `d/dt v_θ` via one forward-mode `jax.jvp`. Works for both
  parametrizations.
- **`consistency`** — MSE endpoint consistency with an EMA target.
- **`endpoint`** — **cross-entropy** endpoint consistency (Roos-2026 ECLD flavour), better
  scaled for categorical data than MSE.
- **`bootstrap`** — **teacher-free** self-distillation: trains the map from its own
  **semigroup** property `X_{s,t} = X_{u,t}∘X_{s,u}` (EMA target) plus a diagonal velocity
  anchor to the analytic Dirichlet field. **No denoiser needed** — the map teaches itself.

**Controllability survives the jump.** Set `fm_cfg_weight>0` to distill a *guided* teacher,
and `flow_map_generate(…, cfg_weight=w)` applies CFG at sampling (blending endpoint
distributions or velocities). Guided generation costs 2 NFE/jump — accounted for honestly on
the frontier. The flow-map points (1–2 jumps) land on the controllability–NFE curve via
`eval/frontier.py`.

> **Naming honesty (important for the paper).** "Categorical / simplex flow maps" is **not a
> novel method here** — it is established prior art with at least three concurrent 2026
> papers: Categorical Flow Maps (Roos et al.), Discrete Flow Maps (Potaptchik et al.), and
> FMLM (Lee et al.), on top of Generalised Flow Maps (Davis et al. 2025) and Dirichlet FM's
> own 1-step distillation (Stark et al. 2024). The project **adopts**, not invents, the method;
> the teacher-free bootstrapping on this substrate is a useful engineering datapoint, not a new
> method. The defensible contribution is the **application** to function-conditioned enhancer
> design and the **controllability–NFE frontier**.

> **Framing (repeat to yourself).** A complete, impressive portfolio result already lands
> at the end of **Phase 3** (baselines + distillation + the Pareto curve). Phase 4 is fully
> implemented and trains/generates (verified by 18 unit tests on synthetic data), but the
> actual FBD/controllability numbers need a real training run; ship it as the exploratory
> frontier and the few-step point on the curve, not as a methodological novelty.

---

## 11. The evaluation harness — what each metric actually tells you

Built in Phase 0, before generation. Four questions, four metric families:

```mermaid
flowchart TB
    GEN["generated sequences"]
    Q1["Q1 — 'Did I hit the function I asked for?'<br/>ON-TARGET MAE: |oracle(gen) − requested (dev,hk)|<br/>SPECIFICITY: dev−hk separation (one high, one low)<br/>► ORACLE-HACKING guard: also score with a HELD-OUT oracle; report both"]
    Q2["Q2 — 'Does my distribution match real enhancers?'<br/>FBD: Fréchet distance in oracle-embedding space (primary; FIX embedder once)<br/>k-mer JS: Jensen–Shannon of 3–6-mer frequencies · GC content distribution"]
    Q3["Q3 — 'Biologically plausible (grammar, not just vocabulary)?'<br/>MOTIF enrichment vs JASPAR (FIMO / PWM scanner)<br/>+ inter-motif SPACING and co-occurrence ← the 'syntax' check"]
    Q4["Q4 — 'Did it just memorise the training set?'<br/>max identity / pairwise edit distance to train · per-position entropy"]
    GEN --> Q1
    GEN --> Q2
    GEN --> Q3
    GEN --> Q4
```

**Why FBD needs a fixed embedder.** FBD is FID-for-DNA: it compares the *means and
covariances* of generated vs. real sequences inside the oracle's penultimate layer. If you
change the embedder mid-project, numbers from different days are incomparable. Train the
oracle once, freeze it, and treat its embedding space as a ruler.

---

## 12. The baselines — and why each one exists (Phase 3, Supporting)

A result is only legible against fair comparisons. The rule is absolute: **identical data
and splits, or the comparison is meaningless.** Three baselines, each chosen to make a
*specific* claim about the flow model legible.

```mermaid
flowchart TB
    FM["the FLOW model<br/>(simplex Dirichlet FM)"]
    AR["AR baseline (autoregressive LM)<br/><b>what:</b> compact decoder-only transformer, one base at a time, left→right<br/><b>why:</b> the foil for the non-autoregressive + SPEED pitch; sampling costs<br/>NFE = L (one forward per position) → far-right anchor of the Pareto curve"]
    DIFF["Diffusion baseline (masked / absorbing D3PM-style)<br/><b>what:</b> replace tokens with [MASK]; predict clean tokens; iteratively unmask<br/><b>why:</b> the diffusion foil. Masked discrete diffusion is a SPECIAL CASE of<br/>discrete flow matching — same target, different corruption + sampler"]
    DFM["Discrete FM (CTMC route — Campbell/Gat 2024)<br/><b>what:</b> flow matching DIRECTLY on the discrete state space (CTMC, factorized velocity)<br/><b>why:</b> design-axis contrast; shows you know BOTH families and why you<br/>chose the simplex path for guidance + acceleration"]
    FM -.->|"compared against"| AR
    FM -.->|"compared against"| DIFF
    FM -.->|"compared against"| DFM
```

**Fairness mechanism in the code:** the diffusion and discrete-FM baselines reuse the *same*
DiT denoiser as the flow model (with the `[MASK]` id mapping to the uniform simplex point), so
any quality gap reflects the generative **process**, not the architecture or data.

---

## 13. Datasets

```
   PRIMARY ─ DeepSTARR  (Drosophila S2, UMI-STARR-seq)
     • genome-wide, L ≈ 249 bp
     • quantitative dev + hk activity labels
     • a ready-made predictor for the oracle loop
     → the tightest, most quantitative design loop; shortest sequences = fastest iteration.
       THIS is the dataset for the core result.

   SECONDARY ─ Drosophila fly-brain enhancers  (Janssens 2022; split per Taskiran 2023)
     • ~104k sequences, L = 500
     • 81 cell-type classes from scATAC-seq
     → pull in ONLY to (a) reproduce the Dirichlet-FM categorical-conditioning benchmark, or
       (b) demonstrate multi-class conditioning beyond the two DeepSTARR scalars.
```

**Design rule that keeps the second dataset cheap.** Keep the data harness generic — a
`Dataset` interface with `encode`/`decode`, explicit splits, and a `condition` field that can
be *either* a 2-vector *or* a class id (recorded by `ConditionSpec`). Then adding fly-brain is
trivial and doesn't fork the codebase. Reference-genome windows (dm6/GRCh38) remain available
for optional unconditional pretraining / capacity checks.

```
   ConditionSpec(kind="vector", dim=2)        ← DeepSTARR (dev, hk)
   ConditionSpec(kind="class",  num_classes=81) ← fly-brain cell types
        └── the model's ConditionEmbedder reads this and self-configures (MLP vs Embed).
            Swapping datasets touches NO model code.
```

---

## 14. The JAX / Flax engineering (why this stack, and what will fight you)

### 14.1 The stack

```
   Flax NNX     current recommended API for new projects (PyTorch-like explicit state)
   Optax        AdamW, cosine schedule + warmup, gradient clipping
   Orbax        checkpointing
   diffrax      ODE integration for sampling (BUT we default to a hand-rolled fixed-step
                Euler/Heun so reported NFE is exactly the number we report)
   grain / tfds data loading ; jaxtyping for shape safety ; einops optional
   wandb        logging
```

### 14.2 Why JAX is a genuinely good fit (not just taste)

```
   jax.jit        the whole train step → one fused XLA program
   jax.vmap       the per-position simplex ops → vectorized for free
   jax.lax.scan   the sampling ODE loop AND reflow coupling generation → each compiles to
                  ONE XLA program (no Python loop overhead)
   jax.jvp        ★ the real differentiator ★ — flow-map self-distillation needs the
                  tangent condition: a directional derivative of the velocity in the TIME
                  input. forward-mode AD (jax.jvp) computes (v, d/dt v) in ONE forward pass.
                  This is the place JAX cleanly beats eager frameworks.
   jax.sharding   easy multi-device scaling ; bf16 mixed precision
```

_The JVP picture (Phase 4):_

```mermaid
flowchart LR
    F["flow_map_velocity(model, xs, s, t, c)"] -- "differentiate w.r.t. t<br/>(forward-mode, one pass)" --> J["jax.jvp returns BOTH<br/>v AND d/dt v"]
    J --> G["OUTER parameter gradient<br/>= ordinary reverse-mode grad"]
    G --> N["composing reverse-over-forward AD<br/>is exactly what JAX makes clean"]
```

### 14.3 Things that will bite you (these have dedicated guards — see §17)

```
   PRNG discipline      thread jax.random keys explicitly (NNX nnx.Rngs); the Dirichlet
                        path needs FRESH keys every step.
   Dirichlet numerics   use jax.random.dirichlet/gamma; the score uses digamma/incomplete-
                        Beta terms (jax.scipy.special). Work in LOG space, clip near the
                        vertices — this instability is the problem the method SOLVES, so
                        respect the boundary.
   EMA of parameters    essential for FM/diffusion sample quality; keep an EMA copy and
                        SAMPLE FROM IT, not the raw params.
   CFG plumbing         null-token dropout at train time; one batched cond/uncond pass at
                        sample time.
   NNX functional purity use nnx.jit / split-merge correctly with stateful modules.
```

### 14.4 Repo layout (where everything lives)

```
   enhancer-flow/
     data/    loaders, tokenization, splits, condition adapter (vector | class)
     models/  DiT-style denoiser (NNX), AR baseline, flow-map model
     flow/    Dirichlet paths, closed-form vector field, samplers (ODE, 1-step),
              discrete diffusion + discrete FM baselines, CFG guidance
     accel/   distillation, reflow, flow-map self-distillation, consistency
     oracle/  DeepSTARR (re)train + eval embeddings, held-out oracle
     eval/    FBD, k-mers, motifs (FIMO/PWM), diversity, NFE-quality frontier + plot
     conf/    Hydra config groups (config.yaml + experiment/*.yaml)
     tests/   all run on synthetic data → `pytest -q` is the fast green-light
     train.py  train_baseline.py  train_accel.py  train_flowmap.py  sample.py
```

(The `CODE_GUIDE.md` companion walks every module function-by-function in this layout.)

---

## 15. Phased milestones & honest framing

### 15.1 The plan, week by week

```mermaid
flowchart TB
    W1["Phase 0 — Foundations (week 1)<br/>env · DeepSTARR pipeline · oracle trained/loaded · FULL eval harness GREEN on real data<br/>'every metric trustworthy before any generation'"]
    W2["Phase 1 — Unconditional Dirichlet FM (week 2)<br/>reach a sane FBD; confirm motifs / k-mers look real<br/>(Core: simplex modelling)"]
    W3["Phase 2 — Conditional + CFG (week 3)<br/>(dev, hk)-targeted design; on-target + specificity; CFG-weight sweep figure<br/>(Core: conditional generation)"]
    W4["Phase 3 — Baselines + acceleration (week 4)<br/>AR + diffusion + discrete-FM baselines; distillation → reflow<br/>► produce the NFE-vs-QUALITY PARETO CURVE (Supporting + first half of Advanced)"]
    W56["Phase 4 — Flow maps / consistency (weeks 5–6, STRETCH)<br/>categorical flow-map self-distillation; push to 1–2 steps; ablations; write-up<br/>(Advanced frontier)"]
    W1 --> W2 --> W3 --> W4 --> W56
    W4 -. "a STRONG portfolio result already lands HERE" .-> DONE["✓ paper-shaped story that answers the central question;<br/>Phase 4 is the exploratory cherry, not a prerequisite for 'done'"]
```

### 15.2 Risks & honest framing (say these out loud in the write-up)

- **No wet-lab validation.** The oracle is the ceiling of the claims — say so, and defend it
  with held-out / ensemble oracles + motif evidence (§11).
- **Simplex numerics are the crux** — budget time for stability (§14.3).
- **Reflow / flow maps on discrete-simplex data are research-grade.** Frame Phase 4 as
  exploratory; the project is already complete and impressive at Phase 3.
- **Fair baselines matter** — identical data/splits, or the comparison is meaningless (§12).

---

## 16. What to actually run, in order (the onboarding checklist)

```
   STEP 0  pip install -e .  (+ jax for your accelerator) ; run the smoke tests:
           pytest -q                          # everything green on synthetic data
           python -m enhancer_flow.train experiment=smoke
           python -m enhancer_flow.sample --smoke
           python -m enhancer_flow.eval.frontier --smoke

   STEP 1  download data + train oracle (Phase 0):
           python -m enhancer_flow.data.deepstarr --data_dir ./data_cache
           python -m enhancer_flow.oracle.train ...           # → freeze it
           ► confirm: oracle Pearson r on (dev,hk) is sane; FBD on real-vs-real ≈ 0

   STEP 2  Phase 1 unconditional FM:
           python -m enhancer_flow.train experiment=phase1 use_wandb=true
           ► confirm: FBD drops; k-mers & motifs look real

   STEP 3  Phase 2 conditional + CFG:
           python -m enhancer_flow.train experiment=phase2 use_wandb=true
           python -m enhancer_flow.sample --ckpt runs/... --cfg 0,1,2,4
           ► confirm: on-target MAE low; dev/hk specificity moves as requested

   STEP 4  Phase 3 baselines + acceleration:
           python -m enhancer_flow.train_baseline experiment=phase3_baseline mode=ar
           python -m enhancer_flow.train_baseline ... mode=diffusion
           python -m enhancer_flow.train_baseline ... mode=dfm
           python -m enhancer_flow.train_accel ... mode=distill teacher_dir=runs/phase2...
           python -m enhancer_flow.train_accel ... mode=reflow  teacher_dir=runs/phase2...
           python -m enhancer_flow.eval.frontier --ckpt ... --distilled ...
           ► THE HEADLINE: the NFE-vs-quality Pareto curve  ← you have a project here

   STEP 5  Phase 4 (stretch): flow maps / consistency
           python -m enhancer_flow.train_flowmap ... mode=lmm          teacher_dir=...
           python -m enhancer_flow.train_flowmap ... mode=consistency  teacher_dir=...
           ► push 1–2 NFE points onto the curve; frame as exploratory
```

---

## 17. The five things that will bite you (and where they're handled)

| Trap                       | Symptom                                                 | Where the repo guards it                                                           |
| -------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| **Simplex numerics**       | NaNs near corners; field blows up                       | log-space + `EPS` clipping in `flow/paths.py`; work near the boundary deliberately |
| **Missing `da/dt` factor** | field looks fine but never reaches the corner; bad FBD  | baked into `_dirichlet_c_factor`; verified by `test_dirichlet_field.py`            |
| **No EMA**                 | sample quality much worse than loss suggests            | `update_ema` in `train.py`; **sample from EMA params**, not raw                    |
| **NFE not comparable**     | acceleration "wins" are an artifact of adaptive solving | fixed-step Euler/Heun in `flow/sampler.py`; NFE counted explicitly                 |
| **Oracle hacking**         | great on-target, weird sequences                        | held-out oracle variant in `oracle/deepstarr.py`; report both + motif checks       |

---

## 18. Key references (read in this order)

```
   1. Stark, Jing, Wang, Corso, Berger, Barzilay & Jaakkola, 2024 — Dirichlet Flow
        Matching with Applications to DNA Sequence Design.  ICML 2024.  arXiv:2402.05841.
        code: github.com/HannesStark/dirichlet-flow-matching
        the core method + FBD + 1-step distillation. (start here)
   2. de Almeida, Reiter, Pagani & Stark, 2022 — DeepSTARR predicts enhancer activity
        from DNA sequence and enables the de novo design of synthetic enhancers.
        Nature Genetics 54, 613–624.  doi:10.1038/s41588-022-01048-5.
        the dataset, the oracle, and prior art for de novo enhancer design.
   3. Campbell et al., 2024 ; Gat et al., 2024 — Discrete Flow Matching.
        (Campbell arXiv:2402.04997 ; Gat arXiv:2407.15595)
        the discrete-state (CTMC) alternative / comparison family.
   4. Lipman et al., 2022 (Flow Matching for Generative Modeling, arXiv:2210.02747) ;
        Albergo & Vanden-Eijnden, 2022 (Stochastic Interpolants) ; Liu et al., 2022
        (Rectified Flow, arXiv:2209.03003) — the FM foundations (the §4.0 lineage).
   5. Boffi, Albergo & Vanden-Eijnden, 2024 — Flow Map Matching (arXiv:2406.07507) ;
        2025 — "How to build a consistency model: learning flow maps via
        self-distillation" (NeurIPS 2025, arXiv:2505.18825). The acceleration
        framework; unifies consistency / shortcut / mean-flow as one design space.
   6. Categorical Flow Maps (Roos, Davis, Eijkelboom et al., 2026, arXiv:2602.12233;
        "Scaling Categorical Flow Maps" arXiv:2605.07820); Discrete Flow Maps
        (Potaptchik et al., 2026); Generalised Flow Maps (Davis et al., 2025) —
        simplex/categorical flow maps for discrete data. These are ESTABLISHED PRIOR
        ART for the method, not our novelty. The project's contribution is the
        APPLICATION to function-conditioned enhancer design + the controllability–NFE
        frontier, NOT the flow-map method itself (see the paper). The repo's `endpoint`
        parametrization is the Roos-2026 categorical map.
   7. Peebles & Xie, 2023 — Scalable Diffusion Models with Transformers (DiT,
        arXiv:2212.09748) — the AdaLN-Zero backbone our denoiser adapts.
   8. Ho & Salimans, 2022 — Classifier-Free Diffusion Guidance (arXiv:2207.12598) —
        the CFG knob behind Phase 2's controllability.
   9. Janssens et al., 2022 ; Taskiran et al., 2023 — fly-brain enhancers
        secondary dataset / categorical-conditioning benchmark.
```

---

## 19. Glossary (keep this tab open)

- **Simplex `Δ³`** — the tetrahedron of probability vectors over {A,C,G,T}; corners = bases.
- **Prior** — the `t=0` distribution we start from: per-base uniform `Dir(1,1,1,1)` (the center).
- **Probability path `p_t`** — how the prior morphs into the data as `t: 0→1`.
- **Velocity field `v(x,t)`** — the direction+speed that pushes samples along the path.
- **Denoiser `x̂₁`** — the network's predicted clean-base distribution; the velocity is derived from it.
- **NFE** — Number of Function Evaluations = network forward passes during sampling = the cost axis.
- **CFG** — Classifier-Free Guidance: blend conditional & unconditional velocities to control strength.
- **FBD** — Fréchet Biological Distance: FID computed in the oracle's embedding space.
- **Oracle** — frozen sequence→activity CNN (DeepSTARR); grades generations, never trains the generator.
- **Flow map `X_{s,t}`** — learned operator that jumps a state from time `s` to `t` in one shot.
- **JVP** — Jacobian-vector product (forward-mode AD); computes the flow-map tangent term cheaply.
- **Reflow** — retrain on (noise,sample) pairs to straighten trajectories for fewer steps.
- **Dirichlet distribution `Dir(α)`** — the natural distribution *over* the simplex; concentration `α` controls how peaked it is. `Dir(1,1,1,1)` = uniform over `Δ³` (our prior); large `α_i` = mass piled on corner `i`.
- **Beta distribution `Beta(a,b)`** — the 1-D marginal of a single simplex coordinate under the Dirichlet path; its mean `a/(a+b)` is why concentration must grow to `t_max` for a coordinate to reach 1 (§6.3).
- **DiT** — Diffusion Transformer (Peebles & Xie 2023): a transformer that injects conditioning via AdaLN. Our denoiser is a DiT with a conv stem.
- **AdaLN-Zero** — Adaptive LayerNorm where the per-block scale/shift/gate are produced from the conditioning vector and the producing layer is **zero-initialised**, so each block starts as the identity (stable fresh model).
- **EMA** — Exponential Moving Average of the parameters kept alongside training; you **sample from the EMA copy**, not the raw weights — it markedly improves FM/diffusion sample quality.
- **Euler / Heun** — fixed-step ODE integrators. Euler = 1 velocity eval/step (NFE=steps); Heun = a predictor+corrector, 2 evals/step (NFE=2·steps), more accurate per step.
- **Semigroup property** — `X_{s,t} = X_{u,t}∘X_{s,u}`: one big jump equals two chained jumps. It *defines* a flow map and is what the teacher-free `bootstrap` mode trains against directly.
- **Stochastic interpolant** — the Albergo–Vanden-Eijnden framing of flow matching: define an explicit time-interpolation between prior and data, then regress its velocity. The conceptual parent of the Dirichlet path here.
- **CTMC** — Continuous-Time Markov Chain: the discrete-state route to flow matching (Campbell/Gat) used by the `discrete_fm` baseline — jumps between A/C/G/T rather than flowing on the simplex.
