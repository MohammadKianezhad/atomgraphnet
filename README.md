# AtomGraphNet

AtomGraphNet is a graph neural network that predicts how the atoms of a crystal move when the
material is loaded. Given the atoms at one loading increment and the shape of the periodic cell
at the next one, it predicts every atom's displacement. Applied step by step, it reproduces an
entire molecular dynamics (MD) loading path at a fraction of the cost of the simulation.

<p align="center">
  <img src="docs/overview.png" width="100%" alt="AtomGraphNet pipeline: reference MD, thermal smoothing, graph construction, mixture-of-experts graph network and autoregressive rollout, with one processor layer and the training recipe shown in detail">
</p>

The repository contains the full pipeline: reference MD with LAMMPS, removal of thermal noise,
construction of the training graphs, multi-GPU training, and autoregressive rollout.

## Method

**Graph.** Atoms are nodes and every pair closer than 3.5 Å is connected by two directed edges.
Bonds are taken from the relaxed reference cell, and periodic images are handled with the
minimum-image convention.

| | Features |
|---|---|
| Node (33) | position; change of the distances to the 12 cell edges over the coming increment, measured from the current and from the reference cell; accumulated deformation gradient `F_xx, F_yy, F_xy`; one-hot structure class |
| Edge (4) | bond vector `x_dst - x_src` and its length |
| Target (3) | displacement to the next frame |

The **structure class** comes from the centrosymmetry parameter (CSP) of each atom's 12 nearest
neighbours: crystalline (CSP ≤ 0.25 Å²), distorted (0.25-1 Å²) and defect core or surface
(> 1 Å²). Features are standardised; columns that never vary are dropped.

**Network.** An encoder-processor-decoder in the style of MeshGraphNets: MLP encoders lift node
and edge features to 128 dimensions, 15 residual message-passing layers update edges and then
nodes, and an MLP decoder returns the displacement. MLPs have two hidden layers, SiLU and
LayerNorm.

**Mixture of experts.** Atoms in the perfect lattice, near a dislocation and at a free surface
follow different mechanics, so the processor can give each regime its own parameters
([`atomgraphnet/model/blocks.py`](atomgraphnet/model/blocks.py)):

- *Node experts:* every node update has three MLPs, one per structure class. Each atom is updated
  by the expert of its class.
- *Edge experts:* every edge update has nine MLPs, one per pair (class of source, class of
  destination). A bond between a crystalline atom and a dislocation-core atom is therefore
  handled differently from a bond inside the perfect lattice.

Routing is `fixed` by default: the class decides the expert, and only the selected expert is
evaluated. With `routing: learned`, a gate network adds learned logits to a class prior,
`softmax(gate(x) + s * prior)`. Its last layer starts at zero, so training starts from the
class-based routing and is free to move away from it; `hard_routing` uses the arg-max expert in
the forward pass and a straight-through estimator in the backward pass. Setting
`moe_nodes: false` and `moe_edges: false` gives the plain network.

**Loss.** A mean squared error on the displacement in which atoms of the distorted and defect
classes weigh 6 times more than crystalline atoms, and every frame is scaled by
`1 + 2 f`, where `f` is the fraction of its atoms outside the crystalline class. A second term
(weight 0.01) compares the local Green-Lagrange strain `E = (FᵀF - I)/2` of the predicted and
true displacements, with `F` fitted by weighted least squares over each atom's bonds. It
penalises predictions that move atoms by the right amount on average but distort the lattice.

**Training data.** Each sample is a transition between two frames of a trajectory with a random
stride of 3 to 9 increments, so the network sees the range of step sizes it meets during
rollout. Trajectories are walked twice through the elastic part and 45 times through the window
around the first dislocation (found with OVITO's dislocation analysis), because plastic events
are short but set the stress response. Input positions are perturbed with a random walk
(standard deviation 0.03 Å at the end of a walk) and the targets are measured from the perturbed
positions, which teaches the network to pull a drifted configuration back towards the true path
and helps keep long rollouts on track.

<p align="center">
  <img src="docs/md_regimes.png" width="100%" alt="One reference load path: raw and smoothed atoms at the first slip event, and the stress response with the fraction of crystalline, distorted and defect atoms along the path">
</p>
<p align="center"><sub>One of the 2,600 reference load paths (MD data, not model output). Atoms are coloured by the
structure class that routes them to an expert; the classes change exactly where the stress drops.</sub></p>

**Reference simulations.** A periodic 10×10×10 fcc cell (4,000 atoms, Ni-Al EAM potential) is
relaxed by energy minimisation and 30,000 NPT steps at 300 K. Each load case prescribes a total
deformation gradient with `F_xx = 1 + 0.025 i`, `F_yy = 1 + 0.025 j` and
`F_xy = F_yx = 0.025 k` for `i, j, k ∈ {0, …, 8}`. The path is split into increments of at most
5·10⁻⁴ strain whose size decays geometrically (factor 0.99), applied with `fix deform` under
`nvt/sllod` at a strain rate of 0.002 ps⁻¹. Trajectories are smoothed with a moving average
whose weights follow the distance travelled by each atom, which removes thermal vibration but
keeps sudden jumps such as a passing dislocation sharp.

## Rollout against MD

<p align="center">
  <img src="docs/gnn_vs_md.png" width="100%" alt="Autoregressive rollouts of AtomGraphNet compared with the reference MD: atoms coloured by non-affine displacement through the first slip event in MD and in the rollout, a parity plot of per-atom displacements, and the position error along two rollouts">
</p>
<p align="center"><sub>Model with node and edge experts on the load path above, fed only its own predictions
between the start frame and the frames shown. The predicted frames were saved with Gaussian jitter of
0.09 Å per coordinate (used for the stress evaluation), which alone contributes 0.16 Å to the RMS error.</sub></p>

Rolled out from the undeformed cell, the model follows the elastic part of the path for 29 steps
with no growth in error. Restarted from the MD frame at increment 170, just before the first slip,
it reproduces the slip bands and the recovered lattice: 17% of the atoms move more than 1 Å off the
homogeneous deformation, and the predicted displacements match MD with a correlation of 0.96. The
error grows once a later event starts that the rollout does not reproduce (the first slip when
starting from the undeformed cell, the second one near increment 265 when starting from 170).

## Installation

```bash
git clone https://github.com/MohammadKianezhad/atomgraphnet.git
cd atomgraphnet
pip install -e ".[test]"
```

PyTorch and DGL wheels must match each other and your CUDA version; see
[pytorch.org](https://pytorch.org/get-started/locally/) and
[dgl.ai](https://www.dgl.ai/pages/start.html). The code was developed with PyTorch 2.x and
DGL 2.x. Two optional dependencies are needed for parts of the pipeline:

- [LAMMPS](https://docs.lammps.org/Python_head.html) with its Python module (MANYBODY package)
  for `simulate` and for the stress of predicted frames (`conda install -c conda-forge lammps`).
- [OVITO](https://www.ovito.org/python/) (`pip install ovito`) for event detection in `dataset`.
  Without it, set `dataset.detect_events: false` and every trajectory is sampled uniformly.

The interatomic potential is not redistributed. Download `Mishin-Ni-Al-2009.eam.alloy`
(Purja Pun and Mishin, 2009) from the
[NIST Interatomic Potentials Repository](https://www.ctcms.nist.gov/potentials/) and point
`md.potential` to it.

## Usage

Every step reads [`configs/default.yaml`](configs/default.yaml); entries can be overridden on the
command line with `--set section.key=value`.

```bash
# 1. reference MD: relax the cell, then run every load case (split across 8 tasks)
atomgraphnet simulate --task 0 --num-tasks 8

# 2. remove thermal noise
atomgraphnet smooth

# 3. build training graphs (data/dataset/chunk_*.bin)
atomgraphnet dataset

# 4. train on one GPU, or on four with torchrun
atomgraphnet train
torchrun --nproc_per_node=4 -m atomgraphnet train

# 5. roll the trained model out along one load path and write LAMMPS dumps
atomgraphnet rollout --set "rollout.case=[0,8,8]" rollout.stride=5
```

Training writes `runs/moe/history.csv` (training loss, its displacement and strain terms,
learning rate and validation MSE), `checkpoints/best.pt` (lowest validation MSE) and
`checkpoints/last.pt` (used to resume). Every logged epoch also reports the fraction of atoms
and bonds that each expert received. Example batch scripts for SLURM clusters are in
[`slurm/`](slurm).

Useful variants:

```bash
atomgraphnet train --set model.moe_nodes=false model.moe_edges=false train.output_dir=runs/plain
atomgraphnet train --set model.routing=learned train.output_dir=runs/learned
```

The default run uses about 21,000 training transitions of 4,000 atoms each (roughly 20 GB of
graphs held in memory), batches of 12 graphs, Adam with a cosine schedule from 10⁻⁴ to 10⁻⁶,
and mixed precision.

To use a trained model from Python:

```python
from atomgraphnet.rollout import Simulator

sim = Simulator("runs/moe/checkpoints/best.pt")
positions = sim.rollout(reference_snapshot, bounds_per_increment, gradient_per_increment, stride=5)
```

## Repository layout

```
atomgraphnet/
  geometry.py       periodic triclinic cells, neighbour lists, cell deformation
  deformation.py    load cases and increment schedules
  simulation.py     LAMMPS reference trajectories
  smoothing.py      path-weighted moving average
  features.py       centrosymmetry, structure classes, graph construction
  dataset.py        sampling of transitions, event detection, input noise
  normalization.py  feature standardisation
  model/            MLP, plain and mixture-of-experts blocks, network
  losses.py         weighted displacement loss, strain loss
  train.py          training loop (DDP, mixed precision, checkpoints)
  rollout.py        autoregressive rollout, stress of predicted frames
  cli.py            command-line interface
configs/            run configuration
docs/figures/       scripts that draw the figures in this README
slurm/              example batch scripts
tests/              unit tests and an end-to-end test on a synthetic trajectory
```

## Tests

```bash
pytest
```

The tests cover the cell geometry (including the box update against the closed-form
expression), the centrosymmetry parameter, routing of both expert types, the losses (a
homogeneous deformation is recovered exactly), normalisation, and a short end-to-end run from
dataset construction through training to rollout. They run on a CPU in a few seconds.

## Acknowledgements

This work was carried out with Ehsan Haghighat and Omid Rezaei. The network layout follows
MeshGraphNets (Pfaff et al., *Learning Mesh-Based Simulation with Graph Networks*, ICLR 2021) and
its implementation in NVIDIA Modulus; see [NOTICE](NOTICE). Simulations and training used SDSC
Expanse through an NSF ACCESS allocation.

## License

Apache License 2.0. See [LICENSE](LICENSE).
