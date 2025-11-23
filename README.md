# Hierarchical_FL
Implementation of HierFAVG algorithm in [Client-Edge-Cloud Hierarchical Federated Learning](https://arxiv.org/abs/1905.06641) with PyTorch.

## Environment setup
Install the required dependencies before launching any experiments. The PyTorch CPU wheels can be pulled directly from the official index:

```
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

If you already have GPU-enabled PyTorch available, drop the `--extra-index-url` flag and install the requirements normally:

```
pip install -r requirements.txt
```

After installation you should be able to run `python hierfavg.py --help` without import errors.

## Quick Start
### MNIST + LeNet
Run the reference MNIST experiment:

```
python3 hierfavg.py \
  --dataset mnist \
  --model lenet \
  --num_clients 50 \
  --num_edges 5 \
  --frac 1 \
  --num_local_update 60 \
  --num_edge_aggregation 1 \
  --num_communication 100 \
  --batch_size 20 \
  --iid 0 \
  --edgeiid 1 \
  --show_dis 1 \
  --lr 0.01 \
  --lr_decay 0.995 \
  --lr_decay_epoch 1 \
  --momentum 0 \
  --weight_decay 0
```

### Fast smoke test (Phase 1 pipeline)
Once dependencies are installed, you can run a minimal end-to-end check of the atlas flow:

```
bash scripts/run_smoke_example.sh [dataset_root]
```

This launches a single communication round with 2 clients and 1 edge using CIFAR-10, Dirichlet α=0.1 splitting, and GMM extraction enabled. The run persists the serialized Global Atlas to `artifacts/atlases/smoke` so you can inspect or visualize it with `viz.py`.
