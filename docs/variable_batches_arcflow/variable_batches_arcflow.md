# Position-Indexed Arc-Flow MILP for M-Machine Batch Flow Shops with Variable Batch Compositions

## Abstract

This note describes the mixed-integer linear programming (MILP) model implemented in
`src/optimization/models/flowshop/variable_batches/variable_batches_arcflow_general.py`,
with the two-machine specialization in
`src/optimization/models/flowshop/variable_batches/variable_batches_arcflow.py`.
The problem is an $M$-machine flow shop in which jobs are processed in batches and the
composition of a batch may differ between machines. A batch on machine $m$ is limited
by a total size capacity $S_m$ and, optionally, by a maximum number of jobs $c_m$; its
processing time is the maximum processing time of its jobs. The model combines two
ideas: Matin, Salmasi, and Shahvari's (2017) position-indexed representation of
per-machine batches with release-time precedence, and Trindade, de Araújo, and
Fampa's (2021) capacity arc-flow graph, used here once for each batch position on each
machine to encode feasible batch packings. Consecutive machines are chained by job
release variables $r_{j,m}$: the completion of job $j$ on machine $m-1$ releases its
batch on machine $m$. The result is a compact, self-contained formulation that needs
no explicit enumeration of feasible batch configurations.

## 1. Problem Statement

Let $J=\{1,\dots,n\}$ and $\mathcal{M}=\{1,\dots,M\}$ be the sets of jobs and machines.
Each job $j$ has a positive integer size $s_j$ and processing times
$p_{mj}\ge 0$ on every machine $m\in\mathcal{M}$. Machine $m$ has a batch size capacity
$S_m$ and an optional maximum batch cardinality $c_m$. A job must be assigned to exactly
one batch on every machine, and batch compositions may differ across all machines.
Every batch must respect the capacity restrictions of its machine, and its processing
time on machine $m$ is
$$\tau=\max_{j\text{ in the batch}} p_{mj}.$$

Batches on each machine are processed one at a time. Machine 1 starts at time zero
and, because all jobs are available at time zero, there exists an optimal schedule
with no idle time on machine 1. For each job $j$ and each machine $m\ge 2$, the batch
on machine $m$ containing $j$ may start only after $j$'s batch on machine $m-1$ has
finished; different jobs in the same machine-$m$ batch may have different release
times. The objective is to minimize the makespan $C_{\max}$.

Without loss of generality, at most $N=n$ batch positions are considered on each
machine; a user-supplied $n\_batches$ replaces $n$. Empty positions are allowed, but
only as a suffix of each machine's sequence.

## 2. Arc-Flow Batch Packing

The capacity graph of Trindade et al. (2021) is built separately for each machine
$m$, using effective capacity
$$B_m=\min\!\left(S_m,\sum_{j\in J}s_j\right).$$
Let $L=\{L_1,\dots,L_\theta\}$ be the distinct job sizes. The graph has nodes
$V_m=\{0,1,\dots,B_m\}$. A job arc $(a,b)$ with $b-a=\ell\in L$ and $0\le a<b\le
B_m$ exists whenever node $a$ is reachable from node 0. Starting from node 0, a
path of job arcs represents a sequence of jobs whose cumulative sizes never exceed
$B_m$; from any reachable interior node $a\in\{1,\dots,B_m-1\}$, a loss arc
$(a,B_m)$ closes the batch and represents unused capacity at the end of the batch.
Restricting the graph to reachable nodes and loss arcs incident to reachable nodes
is the arc-reduction rule of Trindade et al. (Rules 1–2 in their paper).

Write $A_m$ for the set of job arcs of machine $m$ and $L_m$ for the set of loss
origins (reachable nodes in $\{1,\dots,B_m-1\}$); a loss arc goes from each $a\in
L_m$ to $B_m$. A unit of flow from 0 to $B_m$ therefore describes one feasible
batch configuration: each job arc contributes its difference $b-a$ to the used
size, and loss arcs fill the remainder up to $B_m$. Conversely, any multiset of
jobs whose total size is at most $B_m$ can be ordered arbitrarily along a path from
0, followed by one loss arc (or ending at $B_m$), so the graph represents exactly
all feasible batch packings. Figure 1 illustrates the graph and one highlighted
unit-flow path.

![Capacity graph for capacity 5 and distinct job sizes 2 and 3, with a highlighted unit-flow path forming a batch.](figures/capacity_graph.png)

**Figure 1.** Capacity graph for one machine with $B_m=5$ and distinct job sizes
$\{2,3\}$. Solid arcs above the node line are job arcs; their arc length equals the
job size. Dashed arcs below the node line are loss arcs representing unused
capacity. The highlighted unit flow $0\to2\to4\to5$ uses two size-2 job arcs and a
unit loss arc, representing a batch with two size-2 jobs (total size $4\le5$, one
unit of unused capacity).

## 3. Variables

For each machine $m\in\mathcal{M}$ and batch position $k\in\{0,\dots,N-1\}$:

- $u_{mk}\in\{0,1\}$: equals 1 if position $k$ is used on machine $m$;
- $x_{mkj}\in\{0,1\}$: equals 1 if job $j$ is assigned to position $k$ on machine $m$;
- $s_{mk}\ge 0$: start time of batch $k$ on machine $m$;
- $d_{mk}\ge 0$: duration of batch $k$ on machine $m$;
- $f_{mkab}\in[0,1]$: flow on job arc $(a,b)\in A_m$ for position $k$ on machine $m$;
- $y_{mka}\in[0,1]$: flow on the loss arc from reachable node $a$ to $B_m$.

For each job $j$ and interface between consecutive machines there is a release variable
$r_{j,m}$ for $m=2,\dots,M$, representing the time at which job $j$ becomes available
to machine $m$ (equivalently, its completion time on machine $m-1$). The makespan
variable is $C_{\max}\ge 0$. Define the cumulative machine horizons
$$H_m=\sum_{i=1}^{m}\sum_{j\in J}p_{ij},\qquad H_0=0,$$
and $D_m=\max_j p_{mj}$. We use the bounds
$$0\le s_{mk}\le H_m,\quad 0\le d_{mk}\le D_m,\quad
\sum_{i=1}^{m-1}p_{ij}\le r_{j,m}\le H_{m-1},$$
for $m=2,\dots,M$, and $0\le C_{\max}\le H_M$. For $M=2$ there is one release vector
$r_{j,2}$, written $r_j$ in the two-machine implementation.

## 4. Constraints

### 4.1 Assignment and batch activation

Every job is assigned exactly once on each machine:
$$\sum_{k=0}^{N-1}x_{mkj}=1 \qquad \forall m\in\mathcal{M},\ j\in J. \tag{1}$$

Used positions form a prefix (empty positions are pushed to the end):
$$u_{mk}\le u_{m,k-1} \qquad \forall m\in\mathcal{M},\ k=1,\dots,N-1. \tag{2}$$

Assignments and durations are linked to activation:
$$x_{mkj}\le u_{mk} \qquad \forall m,k,j, \tag{3}$$
$$d_{mk}\le D_m u_{mk} \qquad \forall m,k, \tag{4}$$
$$d_{mk}\ge p_{mj}x_{mkj} \qquad \forall m,k,j. \tag{5}$$

Thus a used batch's duration covers every job assigned to it, and an unused
position has $d_{mk}=0$ and no assigned jobs.

### 4.2 Arc-flow capacity constraints

For every machine $m$ and position $k$:
$$\sum_{(0,b)\in A_m} f_{mk0b}=u_{mk}, \tag{6}$$
$$\sum_{(a,b)\in A_m} f_{mkab}
 =\sum_{(a,c)\in A_m} f_{mkac}+y_{mka}
 \qquad \forall a\in L_m, \tag{7}$$
$$\sum_{(a,B_m)\in A_m} f_{mkaB_m}
 +\sum_{a\in L_m}y_{mka}=u_{mk}. \tag{8}$$

Equations (6)–(8) send one unit of flow from node 0 to node $B_m$ exactly when
position $k$ is active. The continuous flow can split, but it is a convex
combination of $0\to B_m$ paths, each of which fits within capacity $B_m$.

The flow must reproduce the job-size counts assigned to the position:
$$\sum_{j\in J:\,s_j=\ell}x_{mkj}
 =\sum_{(a,b)\in A_m:\,b-a=\ell}f_{mkab}
 \qquad \forall \ell\in L. \tag{9}$$

Combining (6)–(9) implies that the total size assigned to an active batch is at
most $B_m$. Because the $x$ variables are binary, the counts by size are integer;
the continuous flow is only a compact way to certify that those counts fit in a
batch. If a cardinality limit $c_m$ is present, we also impose
$$\sum_{j\in J}x_{mkj}\le c_m u_{mk} \qquad \forall k. \tag{10}$$

### 4.3 Sequencing and timing

Machine 1 has no idle time and starts at time zero:
$$s_{1,0}=0,\qquad
s_{1,k}=s_{1,k-1}+d_{1,k-1}\quad (k=1,\dots,N-1). \tag{11}$$

Every machine $m\ge2$ processes batches in position order and may idle between them:
$$s_{m,k}\ge s_{m,k-1}+d_{m,k-1}
 \quad \forall m=2,\dots,M,\ k=1,\dots,N-1. \tag{12}$$

The release variables link the completion of a job on one machine to the start of its
batch on the next. For every adjacent machine pair $m,m+1$, using the valid big-$M$
value $H_m$:
$$r_{j,m+1}\ge s_{m,k}+d_{m,k}-H_m(1-x_{m,k,j})
 \qquad \forall m=1,\dots,M-1,\ k,\ j, \tag{13}$$
$$s_{m+1,k}\ge r_{j,m+1}-H_m(1-x_{m+1,k,j})
 \qquad \forall m=1,\dots,M-1,\ k,\ j. \tag{14}$$

When $x_{m,k,j}=1$, (13) requires $r_{j,m+1}$ to be at least the completion time of
$j$'s machine-$m$ batch; the other positions are relaxed because
$s_{m,k}+d_{m,k}\le H_m$. When $x_{m+1,k,j}=1$, (14) requires the corresponding
machine-$(m+1)$ batch to start no earlier than $r_{j,m+1}$; otherwise it is relaxed
because $r_{j,m+1}\le H_m$ and $s_{m+1,k}\ge 0$. Hence a job never starts its next
operation before finishing its previous one.

For every source machine $m=1,\dots,M-1$ and position $k$, batch completions are
bounded by the cumulative horizon,
$$s_{m,k}+d_{m,k}\le H_m,$$
which also validates the big-$M$ terms. For $M=2$, constraints (13)–(14) reduce
exactly to the single-release formulation with $r_{j,2}=r_j$ and $H_1$ as big-$M$.

### 4.4 Chaining of machines

The release variables turn the schedule into a chain of job-level handoffs between
consecutive machines. For a fixed job $j$, the pattern is

$$\text{M1 batch completes}\;\to\;r_{j,2}\;\to\;\text{M2 batch starts and completes}
\;\to\;r_{j,3}\;\to\;\cdots\;\to\;r_{j,M}\;\to\;\text{M}_M\text{ batch starts}.$$

At each interface $m\to m+1$, constraint (13) copies the completion time of $j$'s
source batch into $r_{j,m+1}$ when $x_{m,k,j}=1$, and constraint (14) forces the
target batch containing $j$ to wait for that release when $x_{m+1,k,j}=1$. The
big-$M$ terms deactivate all batch positions that do not contain $j$ on the relevant
machine. Since every job is assigned to exactly one batch on every machine, these
local links compose into a full path through all $M$ machines.

This chaining is job-level, not batch-level: the source and target batch positions
need not be the same, and their compositions may differ. Different jobs in the same
target batch can therefore have different release times, and the target batch
effectively waits for its latest-released job. Each interface adds only one release
variable per job and two families of constraints, so the timing linkage grows
linearly with $M$. Figure 2 illustrates the chain schematically and in a concrete
three-machine batch schedule.

![Release-variable chaining across machines, with a conceptual chain and a three-machine schedule.](figures/machine_chaining.png)

**Figure 2.** Chaining machines through job release variables. (a) For a fixed job
$j$, each interface repeats the pattern: completion of $j$'s batch on M$_m$ sets
$r_{j,m+1}$, which releases $j$'s batch on M$_{m+1}$. (b) A feasible three-machine
schedule for four jobs with sizes $s=(4,3,5,2)$,
$p_1=(4,2,3,2)$, $p_2=(3,5,2,4)$, $p_3=(2,3,4,2)$, and $S_1=S_2=S_3=10$. Batch
compositions differ on every machine: M1 uses $\{0,1\},\{2,3\}$; M2 uses
$\{0,2\},\{1,3\}$; M3 uses $\{0,1\},\{2,3\}$. M2 idles until time 7 because job 2
completes on M1 at time 7 ($r_{2,2}=7$), and M3 idles until time 15 because job 1
completes on M2 at time 15 ($r_{1,3}=15$). The arrows show how a completion on one
machine releases the next machine's batch through the corresponding release
variable.

### 4.5 Objective

Because used positions form a prefix, for $n>0$ the final position carries the
last completion time on machine $M$ once unused trailing durations are zero:
$$C_{\max}\ge s_{M,N-1}+d_{M,N-1}. \tag{15}$$
The model minimizes
$$\min\ C_{\max}. \tag{16}$$

![Illustrative two-machine schedule with different batch compositions on M1 and M2.](figures/variable_batches_schedule.png)

**Figure 3.** The two-machine special case $M=2$: four jobs with sizes
$s=(3,4,2,1)$, processing times $p_1=(4,3,2,5)$ and $p_2=(3,4,2,1)$, and
$S_1=S_2=10$. Machine 1 uses batches $\{1,2,3\}$ and $\{4\}$, while machine 2 uses
different compositions $\{1,3\}$ and $\{2,4\}$. Machine 2 idles from time 7 to 9
because job 4 finishes on machine 1 at time 9, illustrating the job-level release
constraints (13)–(14).

## 5. Solution Extraction and Correctness

Given an integer solution, `solve` reads the assignments $x_{mkj}>0.5$ on every
machine, builds the batches on each machine in position order, and recomputes the
actual processing time of each batch as $\max_{j\in B}p_{mj}$. It then constructs
earliest-start times: machine 1 processes its batches consecutively from time zero;
for each machine $m\ge2$, every batch starts at the maximum of the previous
completion on machine $m$ and the machine-$(m-1)$ completion times of all its jobs.
Since longer durations only tighten downstream timing constraints, an optimal
solution can always be chosen with $d_{mk}$ equal to the maximum job time in its
batch; recomputing durations during extraction also removes any harmless slack from
a non-optimal incumbent.

The correspondence between model solutions and schedules is direct:

- A feasible model solution yields a valid schedule: (1) partitions every job on
  each machine; (6)–(9) enforce the size capacity on every machine; (10) enforces
  the optional job count; (11)–(12) prevent overlaps on all machines; (13)–(14)
  enforce job-level precedence across every adjacent machine pair; and (15) bounds
  the final completion.
- Conversely, any feasible schedule can be represented with $N=n$: place each
  machine's batches in its first $K\le n$ positions, set $u_{mk}=1$ for $k<K$ and
  0 afterward, set $x_{mkj}$ from the batch assignments, set $d_{mk}$ to the
  maximum processing time of the batch, shift machine 1 to start at zero without
  idle time (which cannot increase any completion time), set machine starts from
  the earliest-start schedule, set $r_{j,m}$ to the completion time of $j$ on
  machine $m-1$, and choose a single $0\to B_m$ path through the capacity graph for
  each batch using the job sizes followed by a loss arc. Equations (6)–(9) hold
  because the path's job arcs match the batch's size counts.

Therefore the MILP optimum equals the optimal makespan of the original batch
scheduling problem.

## 6. Relation to the Matin and Trindade Models

### Comparison with Trindade et al. (2021)

Trindade et al. study the single-machine problem $1\mid s_j,B\mid C_{\max}$ and
introduce the capacity graph $G=(V,A)$ with job arcs $A^J$, loss arcs $A^L$, and
a feedback arc $(B,0)$. Their formulation (FLOW) replicates one arc-flow structure
per distinct processing time $P_t$, with integer flows $f_{ijt}$, feedback flow
$v_t$ counting batches of that duration, and carry variables $z_{\ell,t}$ tracking
unassigned jobs by size. Its objective is $\sum_t P_t v_t$, and its size grows with
the capacity and numbers of distinct sizes and processing times, not directly with
the number of jobs.

`variable_batches_arcflow.py` and `variable_batches_arcflow_general.py` reuse the
same capacity graph and loss-arc idea, including the reachable-node reductions, but
adapt it to an $M$-machine flow shop with variable composition:

- Instead of one flow structure per distinct processing time, there is one unit
  arc-flow per batch position $(m,k)$ on each machine, connected to the binary
  activation variable $u_{mk}$.
- Processing times are not encoded by duration layers; each position has its own
  continuous duration $d_{mk}$ bounded below by $p_{mj}x_{mkj}$, so jobs with
  different processing times on different machines are handled directly.
- The size-count equalities (9) tie the flow to binary job assignments. This means
  the formulation size scales with $N(|J|+|A_m|)$ per machine, because job
  identities are needed for processing times and inter-machine precedence.
- Explicit start times, sequencing constraints, release variables $r_{j,m}$ at
  every interface, and big-$M$ precedence constraints are added to turn independent
  single-machine packings into an $M$-machine flow-shop schedule.

The continuous flows in this model are sufficient because each active position is
a unit flow: any split flow is a convex combination of feasible capacity paths,
so the aggregated size assigned to the batch still fits within $B_m$.

### Comparison with Matin et al. (2017)

Matin, Salmasi, and Shahvari study the multi-machine flow-shop batch processing
problem with different batch compositions on machines and both size and
cardinality capacities. Their position-indexed MILP has variables $x_{ijb}$ for
job-to-batch assignment, batch processing times $p_{ib}$, batch starts/completions
$s_{ib},c_{ib}$, and job completion variables $c_{ijb}^{\mathrm{job}}$, with
big-$M$ constraints linking consecutive batches and consecutive machines, no idle
time on machine 1, and capacity inequalities
$\sum_j s_jx_{ijb}\le v_i$ and $\sum_j x_{ijb}\le c_i$.

The model described here follows Matin et al.'s position-based scheduling view and
their same notion of independent per-machine batch compositions, size capacity,
optional cardinality capacity, machine-1 no-idle property, and job-level release
precedence. It differs in two main ways:

1. **Capacity representation.** The knapsack inequalities on $x_{ijb}$ are
   replaced by the Trindade-style arc-flow graph for each position. Because the
   flow is a network structure, it gives a stronger and more compact description of
   feasible job-size combinations than a single aggregate knapsack inequality,
   while the count limit remains an explicit linear inequality.
2. **Timing representation.** Instead of separate batch and job completion
   variables with many big-$M$ constraints, the model uses batch start and duration
   variables, one release variable $r_{j,m}$ per job and machine interface, and two
   families of precedence constraints (13)–(14) per interface. It also adds the
   active-prefix symmetry breaking constraints (2).

The generalized implementation has the same multi-machine scope as Matin et al.;
the original two-machine file is a smaller specialization retained for comparison.
In both cases the core binary assignment variables $x_{mkj}$ and the
position-indexed batch schedule remain the same.

## 7. Implementation Notes

The implementation uses Gurobi and is exposed as `build_model`/`solve` in
`variable_batches_arcflow.py` (two-machine specialization) and
`variable_batches_arcflow_general.py` (arbitrary $M$). The generalized version
allocates one release vector per machine interface, uses the cumulative horizons
$H_m$ for start bounds and big-$M$ values, and extracts schedules machine by
machine. For $M=2$ it builds the same variable, constraint, and nonzero counts as
the original two-machine model, so runtime comparisons are direct. The project's
`variable-flowshop` test group runs both on the existing two-machine examples for
that purpose.

The helper `build_graph` in `arc_flow.py` builds the job arcs and loss-arc origins
for a given list of distinct sizes and capacity. Optional `inst.c` or a `max_jobs`
sequence of length $M$ supplies per-machine cardinality limits. The overall horizon
is $H_M=\sum_{m=1}^{M}\sum_j p_{mj}$; running every job as a singleton batch in
input order achieves this bound. Extracted schedules are returned as `MatinBatch`
objects inside a `MatinResult`, whose validator checks per-machine partitions,
capacities, sequencing, and job-level precedence for all $M$ machines.

## References

- H. N. Z. Matin, N. Salmasi, and O. Shahvari. Makespan minimization in flowshop
  batch processing problem with different batch compositions on machines.
  *International Journal of Production Economics*, 193:832–844, 2017.
  <https://doi.org/10.1016/j.ijpe.2017.09.015>
- R. S. Trindade, O. C. B. de Araújo, and M. Fampa. Arc-flow approach for single
  batch-processing machine scheduling. *Computers & Operations Research*,
  134:105394, 2021. <https://doi.org/10.1016/j.cor.2021.105394>
