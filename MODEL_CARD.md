# Model Card

We provide two multitask checkpoints and one CSP-only checkpoint trained on [Alex-20s](https://huggingface.co/datasets/zdcao/alex-20s).

## Multitask

Both multitask checkpoints support de novo generation (DNG) without a chemical formula and crystal structure prediction (CSP) when a formula is provided.

### Multitask v2 (epoch 39,300)

- **Weights**: [Google Drive](https://drive.google.com/file/d/1V5w4aKWjoInsR9qb_4OR7d_etD9wdZfO/view?usp=sharing) | [Hugging Face](https://huggingface.co/zdcao/CrystalFormer/resolve/main/alex20s/multi_v2/epoch_039300.pkl)

We trained this model from scratch with `cfg_drop_prob=0.5`. The training loss scores only [independent fractional coordinates](https://github.com/deepmodeling/CrystalFormer/pull/16) and uses a [joint lattice likelihood](https://github.com/deepmodeling/CrystalFormer/pull/17) with one mixture component shared across the free lattice parameters.

The checkpoint contains only `params`. Use the existing sampler without changes. For fine-tuning, initialize a new optimizer.

### Original multitask checkpoint (epoch 44,000)

- **Weights**: [Google Drive](https://drive.google.com/file/d/1qr-e0C2KrgPhnDOv4sn-FWI0r2pdQ0vk/view?usp=sharing) | [Hugging Face](https://huggingface.co/zdcao/CrystalFormer/resolve/main/alex20s/multi/epoch_044000.pkl)

## CSP-Only

A dedicated crystal structure prediction model, trained with `cfg_drop_prob=0` (formula conditioning is always enabled). This model is optimized for CSP tasks only.

- **Weights**: [Google Drive](https://drive.google.com/file/d/1sudBG-3AEm008_BiDE0y_m8AvNlVXzri/view?usp=sharing) | [Hugging Face](https://huggingface.co/zdcao/CrystalFormer/resolve/main/alex20s/csp/epoch_046000.pkl)

## Model Architecture

All three checkpoints use the same Transformer architecture.

```python
params, transformer = make_transformer(
        key=jax.random.PRNGKey(42),
        Nf=5,
        Kx=16,
        Kl=4,
        n_max=21,
        h0_size=256,
        num_layers=16,
        num_heads=8,
        key_size=32,
        model_size=256,
        embed_size=256,
        atom_types=119,
        wyck_types=28,
        dropout_rate=0.1,
        attn_dropout=0.1,
        widening_factor=4,
        sigmamin=1e-3
)
```

## Training Dataset

**[Alex-20s](https://huggingface.co/datasets/zdcao/alex-20s)**: ~1.7M general inorganic materials curated from the [Alexandria database](https://alexandria.icams.rub.de/), filtered by:
- Energy above hull: $E_{hull} < 0.1$ eV/atom
- Structure complexity: no more than 20 Wyckoff sites in the conventional cell

## Speeds, Sizes, Times
- Each model contains ~13.8M parameters
- Generating 45,000 crystal samples on a single A100 GPU takes ~440 seconds (~10 ms per sample)