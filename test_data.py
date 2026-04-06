"""
Test script for COCO Captions DataLoader.

Loads the dataset, creates a DataLoader, iterates through 5 batches,
prints shapes/dtypes, and measures time per batch.
"""

import time
from nanochat.coco_dataset import COCOCaptionsDataset, create_dataloader, print_dataset_stats

def main():
    print("=" * 60)
    print("COCO Captions DataLoader Test")
    print("=" * 60)

    # Configuration
    batch_size = 32
    max_length = 512
    num_workers = 0  # Use 0 for accurate timing (no multiprocessing overhead)
    num_batches_to_test = 5

    # Load dataset
    print("\n[1] Loading COCO validation dataset...")
    dataset = COCOCaptionsDataset(split="validation", max_length=max_length)
    print(f"    Dataset size: {len(dataset):,} captions")

    # Print stats
    print_dataset_stats(dataset, dataset.tokenizer)

    # Create DataLoader
    print("\n[2] Creating DataLoader...")
    dataloader = create_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False  # Disable for accurate timing
    )
    print(f"    Batch size: {batch_size}")
    print(f"    Num workers: {num_workers}")
    print(f"    Total batches: {len(dataloader)}")

    # Iterate through batches and measure time
    print("\n[3] Iterating through batches...")
    print("-" * 60)

    batch_times = []
    iterator = iter(dataloader)

    for i in range(num_batches_to_test):
        batch = next(iterator)

        # Measure time for this batch
        start_time = time.perf_counter()

        # Simulate some processing (move to device, etc.)
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        # End timing
        end_time = time.perf_counter()
        batch_time = (end_time - start_time) * 1000  # Convert to ms

        batch_times.append(batch_time)

        # Print batch info
        print(f"\n  Batch {i + 1}/{num_batches_to_test}:")
        print(f"    input_ids:")
        print(f"      shape: {input_ids.shape}")
        print(f"      dtype: {input_ids.dtype}")
        print(f"      min/max: {input_ids.min().item()} / {input_ids.max().item()}")
        print(f"    attention_mask:")
        print(f"      shape: {attention_mask.shape}")
        print(f"      dtype: {attention_mask.dtype}")
        print(f"      unique values: {attention_mask.unique().tolist()}")
        print(f"    time: {batch_time:.3f} ms")

    print("\n" + "-" * 60)

    # Summary statistics
    print("\n[4] Performance Summary:")
    print(f"    Batches tested: {num_batches_to_test}")
    print(f"    Avg time per batch: {sum(batch_times) / len(batch_times):.3f} ms")
    print(f"    Min time per batch: {min(batch_times):.3f} ms")
    print(f"    Max time per batch: {max(batch_times):.3f} ms")

    # Throughput calculation
    tokens_per_batch = batch_size * max_length  # Approximate
    total_tokens = batch_size * len(dataset)  # Full dataset
    print(f"\n    Approximate throughput:")
    print(f"      tokens/batch: {tokens_per_batch:,}")
    print(f"      batches/sec: {1000 / (sum(batch_times) / len(batch_times)):.2f}")

    print("\n" + "=" * 60)
    print("Test complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()