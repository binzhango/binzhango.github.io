---
title: "Cloud GPU training with Lor and Modal"
date: 2026-12-10
author: BZ
description: "Launch a GPU job on Lor, train MemCode on Modal, and use worker logs, loss values, and saved weights to decide whether a run needs a retry."
categories:
  - MACHINE LEARNING
tags:
  - lor
  - modal
  - pytorch
  - gpu-training
---

My laptop reported an error at the end of a MemCode training run. By then, an A100 on Modal had finished 100 optimizer updates and saved 914,576,946 bytes of model weights. Running the command again would have paid for the same work twice.

During the NeurIPS 2026 reproduction hackathon, I ran into the opposite problem on Lor. The scheduler accepted a job, but no GPU ever started it. Both incidents changed how I check a run. **Did a worker start? Did the optimizer advance? Can I read the result back?**

<!-- more -->

<figure class="diagram">
<p class="diagram__title">How the checkpoint survived a client error</p>
<div class="diagram__body">
<img class="diagram__wide" data-inline-svg src="/diagrams/cloud-training/checkpoint.svg" alt="The A100 committed weights and ten metric rows to a Modal Volume before returning a receipt. The local client failed to decode the response. A separate read confirmed the checkpoint and metrics." />
<img class="diagram__narrow" data-inline-svg src="/diagrams/cloud-training/checkpoint.narrow.svg" alt="The A100 committed weights and ten metric rows to a Modal Volume before returning a receipt. The local client failed to decode the response. A separate read confirmed the checkpoint and metrics." />
</div>
<figcaption>The worker saved the files before it sent the reply. That ordering gave me a second way to check the run.</figcaption>
</figure>

Lor takes a container image, a command and a resource request. Modal lets you describe the image and GPU in Python, then call a remote function. You can use either independently. I used Lor for part of the Fast KVzip benchmark and Modal for the MemCode training pilot.

To follow along without renting a GPU, skip to the [recorded training results](#read-the-training-results). The CSV, worker log and checkpoint receipt are public.

## Deploy a small job on Lor

An SSH session on my Lor computer was useful for preparing files. A command in that shell runs on that computer. To put a batch job on a GPU and track it in [Lor Compute Jobs](https://lor.mirendil.dev/compute/allocations), I used `lor compute create`.

### Check the queue and the cost

Use Bash with the Lor CLI, `jq` and `uuidgen` installed. Sign in with `lor login` if needed. Start with a read-only inventory check.

```bash
lor compute clusters --gpu-models H100 --tier preemptible --table
lor compute clusters --gpu-models H100 |
  jq -r '.clusters[] | [.cluster_id, (.queue.queue_name // "NO QUEUE")] | @tsv'
```

Use the first command to compare node sizes and prices. The second pairs each cluster ID with your organization’s queue. Skip rows marked `NO QUEUE`. I once saw B300s listed in US East, but my organization had no queue there. Changing the PyTorch image would have had no effect on that rejection.

:::caution[Check the whole node before submitting]
On Lor, my organization paid for the whole node while it held GPUs there. A single GPU alone on an eight-GPU node can cost eight GPU-hours per hour. Check the current node size, tier and estimate before approving a job. Both launch examples below can incur charges.
:::

### Send a training command to the worker

Here is a small teaching example using the PyTorch image from my H100 pilot. It fits one scalar weight to the target 2. Each update halves the remaining error, so you can predict the result before requesting a GPU.

Save this as `smoke.py`. The device name confirms placement, and the numbered log lines confirm that PyTorch ran the backward pass and updated the weight.

```python title="smoke.py"
import torch

print(torch.cuda.get_device_name(0), flush=True)
w = torch.tensor(0.0, device="cuda", requires_grad=True)
optimizer = torch.optim.SGD([w], lr=0.25)

for step in range(1, 6):
    optimizer.zero_grad()
    loss = (w - 2).square()
    loss.backward()
    optimizer.step()
    print(f"step={step} weight={w.item():.4f}", flush=True)

assert w.item() == 1.9375
```

Lor runs the command **inside the image**. The following Bash snippet embeds the short file in the JSON command with `jq --rawfile`. For a project with imports and datasets, build the code into an image, pin its digest and write checkpoints to durable storage. Files on the worker disk disappear when the job ends.

```bash
IMAGE=docker.io/pytorch/pytorch@sha256:7db0e1bf4b1ac274ea09cf6358ab516f8a5c7d3d0e02311bed445f7e236a5d80
jq -n --arg image "$IMAGE" --rawfile code smoke.py \
  '{imageDigest: $image, command: ["python", "-u", "-c", $code]}' > spec.json

read -rp "H100 cluster ID: " CLUSTER_ID
uuidgen > request-key
lor compute create --request-key "$(cat request-key)" \
  --name train-smoke --run-description "Check five SGD updates" \
  --cluster "$CLUSTER_ID" --gpu H100 --tier preemptible \
  --resources '{"workers":1,"accelerator":{
    "kind":"COMPUTE_ACCELERATOR_KIND_GPU","model":"H100","countPerWorker":1}}' \
  --estimated-runtime-seconds 60 --max-runtime-seconds 180 \
  --max-restarts 0 --spec @spec.json > create.json
```

Keep `request-key` and `create.json` in a fresh directory for each attempt. If the network drops before you get a receipt, retry the identical create command with the saved key. Running `uuidgen` again asks Lor for a new job.

### Tell a queued job from a running one

Read the job ID from the receipt. Use `get` for a snapshot and `logs --follow` to watch the worker.

```bash
JOB_ID=$(jq -er '.job.job_id' create.json)
lor compute get --job-id "$JOB_ID" |
  jq '{state, pending_reason, launch_phase, node_ids,
       utilization_percent, release_state, spend}'
lor compute logs --job-id "$JOB_ID" --follow | tee worker.log
```

| Signal | What I check next |
| --- | --- |
| Waiting for admission | Check the organization’s queue and concurrent GPU quota. |
| Waiting for capacity, no nodes assigned | Wait for placement or choose a different eligible cluster. |
| Running, no steps yet | Read the startup logs for image, import or data-loading failures. |
| `step=5 weight=1.9375` | The five updates worked. Check the final state and GPU release. |

On Lor-managed clusters, `utilization_percent` helps distinguish a busy GPU from one waiting on input. A busy GPU could still be initializing the model. Look for increasing step numbers to confirm training.

I once started a timer when I submitted Fast KVzip. Most of the window went to queueing, so the timer stopped a benchmark that had finally begun producing results. I now set a separate limit on how long I will wait for placement. Lor’s `--max-runtime-seconds` applies to each attempt once its command starts. Preemption can still trigger another attempt with `--max-restarts 0`.

To cancel, run `lor compute stop --job-id "$JOB_ID" --request-key "$(uuidgen)"`. Repeat the status check until the job is terminal and the allocation is released. Check metered spend across attempts before starting another one.

## Train MemCode on Modal

For the [MemCode submission](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/tree/c4daa835f30a3a46ddf28a8de813eda5d146adbb), I wanted to know whether the released training loop could learn from dialogue and save usable weights. The Lor pilot waited without getting a GPU. On Modal I ran a bounded version of the loop on one A100 with 80 GB of memory.

### What counts as one update?

The [data loader](https://github.com/Carry-LX/MemCode/blob/7a7257b53a396cd3b7a500977e94f8d27976e6f4/vqvae_training/train_vqvae.py) takes two consecutive turns as context and the next turn as the target. A four-turn conversation produces two overlapping examples. Here is an invented dialogue.

```text
A   Are you taking the train?
B   Yes, the six o’clock one.
C   Which platform?
D   Platform four.

Input A + B  →  predict C
Input B + C  →  predict D
```

The pilot checked that 11,118 DailyDialog training conversations yielded 64,934 pairs. It pinned the dataset and T5-base revisions and seeded Python and PyTorch with `20261201`.

The [V10 model](https://github.com/Carry-LX/MemCode/blob/7a7257b53a396cd3b7a500977e94f8d27976e6f4/src/utils/vqvae_t5_v10.py) compresses T5’s encoder output and maps each vector to one of 1,024 learned entries in a **codebook**. The decoder uses the resulting vectors to predict the response. The loss combines the token prediction error with a vector quantization term.

Each forward pass processes 16 pairs. The loop accumulates gradients over two batches, clips the gradient norm to 1.0 and calls AdamW once. That makes **32 pairs per update**. The last recorded row says `step=199` and `global_step=100` because the batch counter starts at zero and the optimizer advances every other batch.

The loop uses separate target learning rates of `1e-4` for T5 and `1e-3` for the other parameters. It schedules a 10% warmup followed by cosine decay across ten epochs. My 100-update pilot stopped during warmup, well before the first epoch ended.

### Prepare the image and launch

The public Space includes the training scripts and lockfile. With Git, Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/), check out the submitted revision and load the local Modal client.

```bash
git clone https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction memcode
cd memcode
git checkout --detach c4daa835f30a3a46ddf28a8de813eda5d146adbb
cd reproduction
uv sync --locked
source .venv/bin/activate
modal --version
modal run papers/2610.19472/modal_vq_pilot.py --help
```

Run `modal setup` on first use. Check the active profile with `modal profile current` and confirm the workspace can launch paid GPUs. The local client uses Modal 1.7.0. The [launcher](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/blob/c4daa835f30a3a46ddf28a8de813eda5d146adbb/reproduction/papers/2610.19472/modal_vq_pilot.py) builds a separate Linux image with Python 3.11 and PyTorch 2.7.0.

My first GPU worker failed while importing PyArrow. The working image pins PyArrow 20.0.0, pandas 2.2.3 and NumPy 1.26.4. It imports the trainer during the image build so an incompatible dependency fails before training begins.

The function requests one A100, limits execution to 1,200 seconds and mounts the `memcode-v10-pilots` Volume at `/artifacts`. Each call writes to its own directory. The local entry point invokes `train_pilot.remote()`.

### Stream progress while it trains

The submitted pilot writes a CSV row every ten updates and prints a summary at update 100. To see intermediate losses in the live logs, optionally add this line in `papers/2610.19472/lor_vq_pilot.py`, inside `metrics()` just after `step = values["global_step"]`.

```python
print(f"update={step} loss={values['total_loss']:.4f}", flush=True)
```

That file keeps its Lor name because I reused the training code on Modal. For this one-off run, [`modal run`](https://modal.com/docs/guide/apps) starts the app and invokes the entry point. A persistent deployment is unnecessary. Start the paid pilot from the same `reproduction` directory.

```bash
modal run papers/2610.19472/modal_vq_pilot.py
```

Keep that terminal open. In another terminal, activate the same environment and copy the `ap-` ID from the launch URL or `modal app list`. The [app logs](https://modal.com/docs/cli/latest/app) can include the function call ID, which starts with `fc-`. Save it to find the correct checkpoint later.

```bash
source .venv/bin/activate
modal app list
read -rp "Modal app ID: " APP_ID
modal container list --app-id "$APP_ID"
modal app logs "$APP_ID" --show-function-call-id --follow
```

Look for the device line first, then the update counter if you added the print. With the unchanged script, the final worker line starts with `LOR_RECORD vq_100_updates.json`. That line appears **before** the checkpoint save. If you need to abort, use `modal app stop "$APP_ID"` and repeat the container check. Stopping early loses this pilot’s in-memory progress.

## Read the training results

You can inspect the [recorded CSV](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/blob/c4daa835f30a3a46ddf28a8de813eda5d146adbb/results/modal-v10/training_metrics.csv) without renting a GPU. From `reproduction`, open `../results/modal-v10/training_metrics.csv`. Here are four of the ten rows.

| Update | Total loss | Unique codes in batch | T5 learning rate |
| ---: | ---: | ---: | ---: |
| 10 | 183.2204 | 226 | 4.93e-7 |
| 40 | 104.4600 | 77 | 1.97e-6 |
| 70 | 67.9818 | 58 | 3.45e-6 |
| 100 | 32.6591 | 37 | 4.93e-6 |

The [worker log](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/blob/c4daa835f30a3a46ddf28a8de813eda5d146adbb/logs/cloud/20261204T030810Z-r0kQOj/output.log) measures 40.27 seconds between updates 10 and 100. That works out to about **2.23 updates per second** over those 90 updates. Image build, downloads, codebook initialization and the first ten updates fall outside that window.

Loss fell, but the last sampled batch also used just 37 of 1,024 codes. Each row describes one batch. To tell whether the model consistently relies on too few codes, I would count code usage over a fixed validation set across checkpoints. The pilot alone cannot establish that the codebook collapsed or that answer accuracy improved.

### Verify the checkpoint after a client error

The worker wrote the weights, metrics and a JSON receipt, then called `volume.commit()`. The PyTorch version in the reply was a Python object that required `torch` to decode. My local environment only had the client dependencies, so it raised `DeserializationError`. The current launcher converts it to a plain string with `str(torch.__version__)`.

I checked the [Volume](https://modal.com/docs/cli/latest/volume) independently. For your own run, match the call ID from the logs to the directory listing. Download the three files into a fresh local directory.

```bash
VOL=memcode-v10-pilots
modal volume ls "$VOL"
read -rp "Function call ID: " CALL_ID
mkdir "$CALL_ID" && (
  cd "$CALL_ID" || exit 1
  for file in receipt.json training_metrics.csv vqvae_t5_v10_step100.pt
  do
    modal volume get "$VOL" "$CALL_ID/$file" "$file" || exit 1
  done
)
```

Save the following as `verify.py` beside the downloaded files and run `python verify.py` from that directory. Compare against **your own receipt** because another training run may produce different weights.

```python title="verify.py"
import csv
import hashlib
import json
import math
from pathlib import Path

receipt = json.loads(Path("receipt.json").read_text())
weights = Path("vqvae_t5_v10_step100.pt")
assert weights.stat().st_size == receipt["bytes"]
with weights.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == receipt["sha256"]

with open("training_metrics.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert [int(r["global_step"]) for r in rows] == list(range(10, 101, 10))
assert all(math.isfinite(float(r["total_loss"])) for r in rows)
print("Verified weights and 100 updates")
```

The [public receipt](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/blob/c4daa835f30a3a46ddf28a8de813eda5d146adbb/results/modal-v10/checkpoint.json) records the size and digest of my weights. The weights stayed in the private Volume. The pilot saved `model.state_dict()` only. For an exact training restart, also save optimizer and scheduler state, random generator states and the data position at a completed update.

## Resume a benchmark across providers

Fast KVzip gave me a different recovery problem. It benchmarks inference, so each measurement can stand on its own. One pass covered 100 contexts, two methods and four cache retention ratios. That gave me 800 measurements, each with five answers to check.

I identified each result by `(repeat, context, method, ratio)`. The [Modal runner](https://huggingface.co/spaces/binzhango/neurips-2026-fastkvzip-reproduction/blob/d65ace24ec370f2b372eb2937dd72791a4402475/reproduction/papers/2601.17668/modal_resume.py) read a list of verified IDs from Lor, warmed up both methods and skipped the IDs already present. Each worker committed its output after each completed measurement.

| Stopping point | New measurements | Still missing |
| --- | ---: | ---: |
| Lor H100 runs | 129 | 671 |
| First Modal pause | 327 | 344 |
| Remaining Modal runs | 344 | 0 |

The last worker only needed three KVzip measurements at 40% retention, for contexts 95, 96 and 98. That is the benefit of saving individual results. A count of 797 would have told me how much was missing. The IDs told me exactly what to launch.

I recovered all [800 H100 measurements](https://huggingface.co/datasets/binzhango/neurips-2026-fastkvzip-measurements). Three of the KVzip baseline accuracies still differed from the paper, and MemCode still needed the full training schedule and answer-accuracy comparison. The hackathon marked all five of my entries complete. Both of these research claims remained inconclusive.

## Takeaways

**Before retrying, check the last thing the worker saved.** On Lor, check placement before debugging Python. On Modal, read the Volume before assuming a client error erased the run.

For independent evaluations, save each result under a stable ID. For training, save enough state to reproduce the next optimizer update.

If one provider already has the capacity you need, keep the run there. Moving between providers was worthwhile for Fast KVzip because I could carry over 129 verified results and name every missing one.
