# Can changing the noise coupling improve a one-pass student?

Two exact teachers can have the same output distribution and give different supervision for the same noise. An open Ising chain gives us a setting where we can change just this pairing, solve for the best local prediction rule, and calculate the effect on correlations. The experiment assumes observable random bonds and a finite observation radius. It has no learned biological oracle, benchmark data, or checkpoint dependency. No result here establishes an improvement on DeepSTARR.

## Why test this?

[Peng et al., Coupling Models, May 2026](https://arxiv.org/pdf/2605.07193) is the closest comparison I found. The authors learn a Gaussian coupling for one-step discrete generation. Table 2 reports Fly Brain FBD of 12.9 ± 0.3 against 15.8 for distilled Dirichlet FM. The benchmark and scoring setup differ from DeepSTARR. A broad claim that choosing a coupling for one-step generation is new would be untenable.

[Yao, CONDOR, October 2026 revision](https://arxiv.org/abs/2609.06324) studies coherent blocks through coupled noise and self-distillation. [Bai et al., DDMD-V, December 2026](https://arxiv.org/abs/2612.06298) combine distribution matching with a spatiotemporal adversarial loss in video generation. Both motivate looking beyond individual output accuracy. [Mammadov et al., Wasserstein-Tilted Flow Maps, October 2026 revision](https://arxiv.org/abs/2609.27033) instead move a flow toward higher rewards with transport regularization. That changes the target law. Here the scientific question requires the teacher law to stay fixed.

The proposed contribution is a particular comparison between two local decoders, with an all-lag bound and a solvable family of regularized alternatives. The building blocks are established. They include [Edwards–Sokal cluster coloring](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.38.2009) and the [MinHash collision identity](https://www.cs.princeton.edu/courses/archive/spring13/cos598C/broder97resemblance.pdf). I have not established priority for this combination.

## A law-preserving change of teacher

Each of the $L-1$ bonds independently opens with probability $p_e$. Two probabilities govern the left and right portions of the chain. Open bonds form contiguous clusters. Draw independent standard normals $Z_j$ at the sites. Give each cluster $C$ a shared spin in $\{-1,+1\}$ using one of three rules.

- **Left** takes the sign at the leftmost site.
- **Pooled** takes the sign of the sum over the cluster.
- **Priority** takes the sign at the largest $|Z_j|$ in the cluster.

Conditional on the bonds all three give independent fair signs across clusters. For priority, the magnitudes are independent of the signs. Consequently they induce the identical zero-field Ising law with $\tanh J_e=p_e$ for $0\le p_e<1$. In fact each next spin copies its predecessor with probability $p_e$ and otherwise refreshes to an independent fair sign. Thus $\mathbb E[S_iS_{i+d}]=\prod_{e=i}^{i+d-1}p_e$.

The one-pass student sees only the connected portion $V_i=C\cap[i-r,i+r]$ and its noises. It applies the chosen rule to $V_i$ in parallel at every site. No spin is fed into another prediction. This is a local sampling model with explicit bond information. The exact full-chain sampler is already efficient. The objective here is to study restricted information, with no claim about runtime superiority.

All three local rules are Bayes classifiers for their own hard teacher labels. For left, if the left endpoint lies beyond the window, its sign is an independent fair coin. If the view reaches the left radius, the leftmost visible sign breaks any tie and is optimal when that site is the true endpoint. For pooling the hidden sum is symmetric. For priority the winner is either the visible maximum or an unseen independent sign. These statements concern zero-one risk. They do not compare the numerical losses of two neural networks.

### Proposition

At every positive lag, the spatially averaged correlation deficit of priority is no larger than that of left. The inequality is strict at lag one for $r\ge1$ whenever a cluster longer than $r+1$ has positive probability. Priority also weakly lowers average disagreement with its own full teacher compared with left and its corresponding teacher.

**Proof.** Condition on the bonds. Different clusters contribute zero correlation for either decoder. Within a cluster of size $n$, set $m=\min(n,r+1)$. Left reuses the same source on the first $m$ sites, then picks distinct sources. Its sum of correlations at distance $d$ is $(m-d)_+$.

For priority, two outputs have correlation equal to the probability of the same winning index. The maximum magnitude in the union is equally likely to occur at any index. Thus the correlation is $|V_i\cap V_{i+d}|/|V_i\cup V_{i+d}|$. Bounding the denominator by $n$ gives

$$
\sum_{i=1}^{n-d}\mathbb E[\hat S_i\hat S_{i+d}\mid C]
\ \ge\ \frac{1}{n}\sum_{j=1}^n (|V_j|-d)_+
\ \ge\ (m-d)_+ .
$$

The first sum on the right counts how many pairs of windows at lag $d$ contain each index $j$. Visibility is symmetric, and those windows have consecutive centers. Every $|V_j|\ge m$, with strict inequality for some $j$ when $n>r+1$ and $r\ge1$. The teacher's within-cluster correlation is one. Summing across clusters and dividing by $L-d$ proves the deficit claim. Expected error counts in this cluster are $(n-m)/2$ for left and $\frac12\sum_i(1-|V_i|/n)$ for priority, proving the second claim.

For $d>2r$ all these students use disjoint noises, so their correlations vanish even when the teacher is highly correlated. The theorem concerns a spatial average, and does not order individual pairs, arbitrary students, MMD, or pooled versus priority.

## Fitted alternatives

The Gaussian students have one nonnegative unit vector of weights for each pair of clipped left and right extents. Each row vanishes outside the visible interval. Let $w_i$ denote the row embedded in absolute site coordinates. Each output is the sign of $w_i^\top Z$. We maximize

$$
F(w) =
\mathbb E\left[
\frac{1}{L}\sum_i\frac{\sum_j w_{ij}}{\sqrt{|C_i|}}
+\frac{\lambda}{L-1}\sum_{i=1}^{L-1} w_i^\top w_{i+1}
\right].
$$

The first term is agreement in expectation between the student logit and the normalized pooled Gaussian logit. Replacing the latter by its hard sign multiplies this term by $\sqrt{2/\pi}$. The second term encourages neighboring logits to agree. Sampling noise is integrated out analytically using expected maximal cluster counts. The joint-only ablation drops the first term, combined uses $\lambda=2$, pooled uses zero. The sine baseline uses a fixed cosine taper on the visible window.

With $q=w^2$ each row lies on a simplex. The objective is a nonnegative sum of square roots and geometric means, hence concave in $q$. The solver uses damped row-normalized gradients in $w$ and checks a [first-order gap](https://proceedings.mlr.press/v28/jaggi13.html) in $q$. At positive feasible entries the derivative is $(\partial F/\partial w)/(2w)$. Concavity bounds suboptimality by the sum over rows of the maximum derivative minus its row average weighted by $q$. A fit fails if the gap remains above $10^{-8}$. This certificate covers the specified surrogate on the training requests only.

The Gaussian sign disagreement at logit correlation $\rho$ is $\arccos(\rho)/\pi$, by rotational symmetry of a standard Gaussian in the plane spanned by the two projection directions. This yields exact correlation deficits after averaging over cluster sizes. The tests independently check the calculation by simulation.

## Pilot and interpretation

Each replicate used 256 independent training requests for the fitted alternatives. The matched evaluation used two independent probabilities uniform on $[0.2,0.95]$. Stress used $[0.95,0.995]$. The table averages eight exploratory replicates, 256 requests per split and 48 draws per request, with $L=64$ and $r=4$. Lower is better.

| Student | Matched deficit | Matched MMD² | Stress deficit | Stress MMD² |
|---|---:|---:|---:|---:|
| Left | 0.116455 | 0.004895 | 0.790878 | 0.142270 |
| Pooled | 0.069459 | 0.002487 | 0.515136 | 0.113604 |
| Sine | 0.080753 | 0.002976 | 0.512586 | 0.117941 |
| Joint | 0.065147 | 0.002690 | 0.507318 | 0.117760 |
| Combined | 0.065746 | 0.002589 | 0.499476 | 0.115635 |
| Priority | 0.059733 | 0.002336 | 0.481597 | 0.112816 |

Deficit averages teacher minus student correlations at lags 1, 2, 4, 8, 16, equally weighted. MMD² uses the full spin vector with kernel $\exp(-4\,\mathrm{Hamming}(x,y)/L)$ where Hamming counts mismatches. The binary single-site kernel is strictly positive definite and so is its tensor product. The statistic compares the conditional laws at each request, then averages. See [Song et al., December 2026](https://arxiv.org/abs/2612.17659) for related conditional model comparison. Here we have an exact simulator. We share randomness across methods and the reference within a draw and use only **different** draw indices in every kernel term. The unbiased estimate can be negative. The paired intervals printed by the script are ordinary replicate-level Student intervals, not an implementation of that paper's inference procedure.

The regularized Gaussian model improved correlation deficits over pooling but slightly increased MMD². Priority was developed after that observation. Its MMD² gain over pooling under stress is small and its remaining correlation deficit is large. Treat the pilot as hypothesis generation.

## Cluster checklist

From the repository root, verify the CPU implementation and optionally reproduce the pilot.

~~~bash
.venv/bin/python -m pytest -q tests/experiments/test_spin_distillation.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m enhancer_flow.experiments.spin_distillation \
  --start 10 --reps 8 --requests 256 --draws 48 --out research/spin_distillation/pilot.json
~~~

Submit three independent CPU tasks for radii 2, 4 and 8. They use the same replicate indices across radii for pairing, disjoint from the pilot. The script uses the cluster's default account and CPU partition. It requests one CPU and 4 GB per task.

~~~bash
mkdir -p slurm_logs
job=$(sbatch --parsable slurm/spin_distillation.sbatch)
job=$(printf '%s' "$job" | cut -d ';' -f 1)
echo "$job"
~~~

After completion review the results and confirm all three tasks succeeded.

~~~bash
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed
cat slurm_logs/spin_"$job"_*.out
ls research/spin_distillation/"$job"/radius_*.json
~~~

1. Use **matched MMD² at radius 4 against pooled** as the single primary comparison. Each task uses 20 new replicates, 512 requests per split and 64 draws per request. Require the upper end of the paired 95% interval for priority minus pooled to be below zero to describe an improvement.
2. Report the other radii, stress split, lag-specific errors, and all baselines as secondary comparisons. The printed intervals are marginal. Avoid declaring a winner based on whichever comparison happens to clear zero.
3. Check that the mean correlation deficit improves over left and that deficits at lags beyond twice the radius agree across methods. Differences beyond numerical roundoff suggest an implementation issue.
4. If confirmation succeeds, the evidence supports a controlled methods subsection or appendix on coupling under a locality constraint. A claim about a trained enhancer generator, a state-of-the-art benchmark result, or a general benefit of reinforcement learning would need independent evidence.
