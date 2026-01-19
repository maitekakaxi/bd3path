# BD3Path: Structure-Aware and Time-Aware Path Generation via Block-wise Diffusion Modeling

Official implementation of the paper "Structure-Aware and Time-Aware Path Generation via Block-wise Diffusion Modeling".

## Requirements

```bash
conda env create -f requirements.yaml
conda activate bd3path
```

## Training

```bash
python -u main.py \
    loader.global_batch_size=512 \
    loader.eval_global_batch_size=512 \
    loader.batch_size=192 \
    loader.eval_batch_size=192 \
    model=small \
    algo=bd3path \
    data.insert_valid_eos=False \
    model.length=16 \
    mode=train \
    model.attn_backend=flex \
    training.resample=True \
    training.from_pretrained=$PRETRAIN_CKPT
```

## Sampling

```bash
python -u main.py \
    loader.eval_batch_size=1 \
    model=small \
    algo=bd3path \
    algo.T=5000 \
    model.length=$LENGTH \
    block_size=$BLOCK_SIZE \
    mode=sample_eval
```

## Dataset

The repository includes preprocessed trajectory data for Chengdu and Xi'an cities. Raw data files:
- `cleaned_paths_chengdu.csv` - Path sequences (segment IDs)
- `cleaned_times_chengdu.csv` - Travel times for each segment
- `nodes_Chengdu.csv` - Node coordinates
- `segment_time_map.csv` - Segment time statistics

## Model Architecture

The model uses a block-wise diffusion process with:
- Transformer-based backbone (DiT architecture)
- Structure-aware sampling with adjacency constraints
- Time-aware generation conditioned on start time

## Citation

If you use this code, please cite our paper:

```bibtex
@article{bd3path2024,
  title={Structure-Aware and Time-Aware Path Generation via Block-wise Diffusion Modeling},
  author={[Authors]},
  journal={[Journal]},
  year={2026}
}
```

## License

See LICENSE file for details.
