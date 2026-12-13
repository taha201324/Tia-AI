# Training the 1B TiaGPT configuration

## Important hardware reality

GitHub is the source repository and workflow coordinator; ordinary GitHub Actions runners are not a practical place to train this model. The public standard Linux runner currently has 4 vCPUs, 16 GB RAM and 14 GB SSD. A 1,003,718,912-parameter model trained with FP32 AdamW has a theoretical lower bound of about 14.95 GiB for weights, gradients and the two Adam moments alone. Activations, CUDA workspaces, allocator fragmentation, Python and the operating system require additional memory.

The GitHub-managed GPU larger runner currently documented with a Tesla T4 has 16 GB VRAM. It is not suitable for this configuration, and GitHub larger runners require Team or Enterprise Cloud and are billed. The workflow below therefore targets a separately provisioned self-hosted CUDA runner. A 24 GiB CUDA GPU is a hard preflight minimum for the current BF16/checkpointed setup; 48 GiB or more is recommended. This is a minimum engineering guard, not a guarantee of throughput or full-run stability.

The project's current desktop profile (16 GB system RAM and Intel UHD 630, without CUDA) cannot train this 1B model. Do not select CPU or a 16 GB T4 and expect the job to fit.

## Exact model size

Run:

```bash
python -m tia_ai.language_model.parameter_count --config configs/1b.json
```

The configuration uses 26 decoder blocks, 28 attention heads, width 1792, and a 512-token context. Its exact parameter count under the current implementation is **1,003,718,912**. The output head shares the token embedding table.

## Self-hosted runner prerequisites

Register a self-hosted Linux x64 runner for this repository and add the custom label:

`tia-ai-24gb-gpu`

That machine must have:

- Python 3.11 and Git.
- An NVIDIA CUDA driver compatible with its installed PyTorch build.
- PyTorch with CUDA and BF16 support.
- At least 24 GiB GPU VRAM (48 GiB+ recommended).
- At least 64 GB system RAM recommended for checkpoint loading and preprocessing.
- Persistent local storage at `/srv/tia-ai`.
- A prepared token corpus at `/srv/tia-ai/data/processed/corpus.bin`.

Keep the runner private to this repository. Do not use an untrusted pull-request workflow on a self-hosted GPU runner.

## Prepare a licensed corpus on the runner

Place permitted UTF-8 text files under `/srv/tia-ai/data/raw`, then run from a checkout of this repository:

```bash
python -m tia_ai.language_model.prepare_data \
  --source /srv/tia-ai/data/raw \
  --output /srv/tia-ai/data/processed/corpus.bin
```

A 6 MB text file is only enough to test the pipeline; it is nowhere near enough for meaningful pretraining of a billion-parameter model. Use a much larger, clean, deduplicated and appropriately licensed corpus. Do not commit raw text or tokenized datasets to GitHub.

## Run from GitHub Actions

Open **Actions → Train Tia AI 1B → Run workflow**. Keep `run_training` false for the architecture-only check. Set it to true only after the GPU runner and corpus are ready.

The training job saves checkpoints under `/srv/tia-ai/checkpoints` on the persistent self-hosted machine. It deliberately does not commit multi-gigabyte weights to Git. Re-run with resume enabled to continue from the last checkpoint. The job has a six-hour limit; split long training into multiple resumable runs.

## Training settings

The workflow uses micro-batch 1, sequence length 512, gradient accumulation 16, activation checkpointing and BF16 autocast. These reduce activation memory; they do not remove the large parameter, gradient and optimizer-state memory requirement. Check validation loss and sample generations on a held-out dataset before claiming the model has learned useful language behavior.
