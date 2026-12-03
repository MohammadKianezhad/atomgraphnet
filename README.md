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
rollout. Trajectories are walked twice through the elastic part and 45 times through the plastic
part, which runs from 9 frames before the first dislocation (found with OVITO's dislocation
analysis) to 9 frames before the first frame with a void; later frames are not used. Plastic
events are short but set the stress response. Input positions are perturbed with a random walk
(standard deviation 0.03 Å at the end of a walk) and the targets are measured from the perturbed
positions, which teaches the network to pull a drifted configuration back towards the true path
and helps keep long rollouts on track.

<p align="center">
  <img src="docs/md_regimes.png" width="100%" alt="One reference load path: raw and smoothed atoms at the first slip event, and the stress response with the fraction of crystalline, distorted and defect atoms along the path">
</p>
<p align="center"><sub>One of the 2,600 reference load paths (MD data, not model output). Atoms are coloured by the
structure class that routes them to an expert; the classes change exactly where the stress drops.</sub></p>

**Reference simulations.** A periodic 10×10×10 fcc aluminium cell (4,000 atoms; the Al element of the Ni-Al EAM potential) is
relaxed by energy minimisation and 30,000 NPT steps at 300 K. Each load case prescribes a total
deformation gradient with `F_xx = 1 + 0.025 i`, `F_yy = 1 + 0.025 j` and
`F_xy = 0.025 k` (simple shear) for `i ∈ {0, …, 8}` and `j, k ∈ {−8, …, 8}`, which gives 2,600 load
paths that combine tension, compression and shear. Each path is split into `n` equal increments
`dF = F^(1/n)`, with `n` chosen so that no component changes by more than 5·10⁻⁴ per increment
(at most 400), applied with `fix deform` under
`nvt/sllod` at a strain rate of 0.002 ps⁻¹. Trajectories are smoothed with a moving average
whose weights follow the distance travelled by each atom, which removes thermal vibration but
keeps sudden jumps such as a passing dislocation sharp.

## Rollout against MD

<p align="center">
  <img src="docs/gnn_vs_md.png" width="100%" alt="Autoregressive rollouts compared with the reference MD: stress-strain curves of two load paths from the undeformed cell to past failure, snapshots of the defect atoms in MD and in the rollout at four strains, and the share of defect atoms along the path">
</p>
<p align="center"><sub>Rollouts of an earlier, compact version of the network (3 message-passing layers, hidden size 128,
no experts or structure classes) trained on three load paths of a 1,372-atom aluminium cell. Both paths shown are
training paths. The network receives only the undeformed cell and the prescribed cell shape, and its own predicted
positions are fed back at every step. The predicted frames were saved with 0.08-0.10 Å of Gaussian noise per
coordinate in place of thermal vibration, so that their stress can be compared with the stress of the raw MD frames.</sub></p>

Fed only its own predictions for 36-43 steps, the network follows the whole response of the cell: the
elastic rise, the stress drop at the first slip event, hardening, the sudden failure at 13-14% strain and the
residual stress after it. The normal stresses have R² ≥ 0.986 against MD on both paths, and the RMS
error over all three components is 0.20 GPa, against a peak of 9.3 GPa. The shear stress stays below 1 GPa in MD on
these paths and is tracked less closely (R² of 0.41 and 0.76). Failure falls between the same two
saved frames as in MD, 0.3-0.4% of strain apart. The defects are where MD puts them: the same slip planes
appear at the same strain, the share of defect atoms follows MD through nucleation, the partial recovery near
12% strain and failure (slightly below MD afterwards), and the void that opens at failure is as large as in
MD: at the end of path 1, 9.3% of the cell lies more than 2.5 Å from any atom in the rollout and 9.5% in MD.

<p align="center">
  <img src="docs/gnn_new_paths.png" width="100%" alt="Rollouts of the same model on six load paths that were not in its training set, compared with MD">
</p>

On load paths it was not trained on, the same model still follows elastic loading, slip and hardening. When the
applied shear is smaller than in training, the cell fails 0.7-1.7% of strain too early; when the shear changes
sign, the predicted stress keeps rising where MD fails. The figures are drawn by
[`docs/figures/gnn_vs_md.py`](docs/figures/gnn_vs_md.py), which computes the virial stress of every frame with
the EAM potential ([`docs/figures/eam_stress.py`](docs/figures/eam_stress.py)).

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
