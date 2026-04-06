"""
Test script for GPT model initialization and forward pass.

Verifies that:
1. The GPT model initializes correctly with small config
2. Model architecture summary with parameter count prints correctly
3. Forward pass works with COCO caption batch
4. Output shape and loss are computed correctly
"""

import torch
from nanochat.gpt import GPT, GPTConfig, get_small_config, get_tiny_config, get_mini_config, print_model_summary
from nanochat.coco_dataset import COCOCaptionsDataset, create_dataloader

def test_gpt_forward():
    print("=" * 60)
    print("GPT Model Test: Initialization & Forward Pass")
    print("=" * 60)

    # 1. Get small config that fits on T4/L4
    print("\n[1] Creating GPT config (T4/L4 friendly, ~124M params)...")
    config = get_small_config()
    print(f"    vocab_size: {config.vocab_size}")
    print(f"    n_layer: {config.n_layer}")
    print(f"    n_head: {config.n_head}")
    print(f"    n_embd: {config.n_embd}")
    print(f"    sequence_len: {config.sequence_len}")

    # 2. Initialize model
    print("\n[2] Initializing GPT model...")
    model = GPT(config)
    model.init_weights()
    print("    Model initialized successfully!")

    # 3. Print model summary
    print("\n[3] Model Architecture Summary:")
    total_params = print_model_summary(model, config)

    # 4. Load COCO dataset and create a batch
    print("\n[4] Loading COCO validation dataset...")
    dataset = COCOCaptionsDataset(split="validation", max_length=config.sequence_len)
    dataloader = create_dataloader(dataset, batch_size=4, shuffle=True, num_workers=0, pin_memory=False)

    print(f"    Dataset size: {len(dataset):,} captions")
    print(f"    Batch size: 4")

    # Get one batch
    batch = next(iter(dataloader))
    idx = batch["input_ids"]
    targets = idx.clone()  # Use same as targets for language modeling

    print(f"    Batch shape: {idx.shape}")

    # 5. Forward pass
    print("\n[5] Running forward pass...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    idx = idx.to(device)
    targets = targets.to(device)

    print(f"    Device: {device}")

    # Measure forward pass time
    import time
    start_time = time.perf_counter()
    loss = model(idx, targets)
    end_time = time.perf_counter()

    print(f"\n[6] Results:")
    print(f"    Output loss: {loss.item():.4f}")
    print(f"    Loss dtype: {loss.dtype}")
    print(f"    Forward pass time: {(end_time - start_time) * 1000:.2f} ms")

    # 7. Print additional info
    print("\n[7] Additional Info:")
    print(f"    Batch sequence length: {idx.shape[1]}")
    print(f"    Vocab size: {config.vocab_size}")

    # Verify loss is valid (not NaN, not inf)
    assert not torch.isnan(loss), "Loss is NaN!"
    assert not torch.isinf(loss), "Loss is infinite!"
    assert loss.item() > 0, "Loss should be positive!"

    print("\n" + "=" * 60)
    print("SUCCESS: GPT model forward pass completed!")
    print("=" * 60)

    return model, loss


def test_different_configs():
    """Test different model configs to find one that fits memory constraints."""
    from nanochat.gpt import get_small_config, get_tiny_config

    print("\n" + "=" * 60)
    print("Testing Different Model Configurations")
    print("=" * 60)

    configs = {
        "small (~124M params)": get_small_config(),
        "tiny (~50M params)": get_tiny_config(),
        "mini (~20M params)": get_mini_config(),
    }

    for name, config in configs.items():
        print(f"\n{name}:")
        print(f"  layers={config.n_layer}, heads={config.n_head}, embd={config.n_embd}")

        model = GPT(config)
        model.init_weights()

        total = sum(p.numel() for p in model.parameters())
        print(f"  Total params: {total:,} ({total/1e6:.1f}M)")

        # Quick forward pass test
        x = torch.randint(0, config.vocab_size, (2, 32))
        y = model(x, x)
        print(f"  Forward pass: loss={y.item():.4f}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    # Run main test
    model, loss = test_gpt_forward()

    # Test different configs
    test_different_configs()