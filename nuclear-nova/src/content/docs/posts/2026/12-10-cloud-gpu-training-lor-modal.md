---
title: "Cloud GPU training with Lor and Modal"
date: 2026-12-10
author: BZ
description: "What I learned at the NeurIPS reproduction hackathon about waiting for a GPU, reading a loss curve, and deciding when to rerun a job."
categories:
  - MACHINE LEARNING
tags:
  - lor
  - modal
  - pytorch
  - gpu-training
---

My MemCode training run ended with a Python error on my laptop. The last line from the A100 said it had finished update 100. Should I run it again?

I opened the storage volume on Modal. The weights were there, along with all ten rows of training metrics. The error happened when my laptop tried to read the reply. I could fix that locally and keep the run.

During the NeurIPS 2026 reproduction hackathon, I also saw the reverse on Lor. I had a job ID, a successful submission and zero optimizer updates. The job was still waiting for a GPU.

I came away with one question I now ask before retrying a cloud job. **What’s the last thing I can verify independently?**

<!-- more -->

## Why I kept a run that ended in an error

In the [MemCode worker log](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/blob/c4daa835f30a3a46ddf28a8de813eda5d146adbb/logs/cloud/20261204T030810Z-r0kQOj/output.log), the final exception says the local environment is missing `torch`. Earlier in the same log, the GPU reports PyTorch 2.7.0. Both lines were accurate.

The worker ran inside a Linux image with PyTorch installed. My laptop only needed the Modal client to launch the function. The trouble came from a tiny piece of metadata in the reply. `torch.__version__` looked like a string, but Python needed PyTorch to reconstruct the object on my laptop.

<figure class="diagram">
<p class="diagram__title">How the checkpoint survived a client error</p>
<div class="diagram__body">
<img class="diagram__wide" data-inline-svg src="/diagrams/cloud-training/checkpoint.svg" alt="The A100 committed weights and ten metric rows to a Modal Volume before returning a receipt. The local client failed to decode the response. A separate read confirmed the checkpoint and metrics." />
<img class="diagram__narrow" data-inline-svg src="/diagrams/cloud-training/checkpoint.narrow.svg" alt="The A100 committed weights and ten metric rows to a Modal Volume before returning a receipt. The local client failed to decode the response. A separate read confirmed the checkpoint and metrics." />
</div>
<figcaption>The worker committed the files to a Modal Volume before returning the receipt. I could read them even after the client failed.</figcaption>
</figure>

The fix in the [launcher](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/blob/c4daa835f30a3a46ddf28a8de813eda5d146adbb/reproduction/papers/2610.19472/modal_vq_pilot.py) was to return `str(torch.__version__)`. The part I’d reuse in every training job is the order of operations. Write the weights and metrics to [persistent storage](https://modal.com/docs/guide/volumes), commit them, then return a small receipt with the path, byte count and SHA-256 digest.

There’s a limit to what I recovered. The pilot saved the model weights with `model.state_dict()`. I could load those weights for evaluation. To continue training at update 101 with the same optimizer history, I’d also need the AdamW state, learning-rate schedule, random generator states and position in the shuffled data.

## What 100 updates taught me about training

Two columns in the [training CSV](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/blob/c4daa835f30a3a46ddf28a8de813eda5d146adbb/results/modal-v10/training_metrics.csv) changed how I read this run. The loss dropped from 183.22 to 32.66. Over the same interval, the number of distinct codes used in a batch fell from 226 to 37.

| Update | Total loss | Unique codes in batch | T5 learning rate |
| ---: | ---: | ---: | ---: |
| 10 | 183.2204 | 226 | 4.93e-7 |
| 40 | 104.4600 | 77 | 1.97e-6 |
| 70 | 67.9818 | 58 | 3.45e-6 |
| 100 | 32.6591 | 37 | 4.93e-6 |

### Why I’d watch code usage alongside loss

The [MemCode V10 model](https://github.com/Carry-LX/MemCode/blob/7a7257b53a396cd3b7a500977e94f8d27976e6f4/src/utils/vqvae_t5_v10.py) learns to represent a conversation using a **codebook**, a set of 1,024 vectors. It compresses T5’s representation of the conversation, picks the nearest code for each compressed vector and uses those codes to help predict the next reply.

The [data loader](https://github.com/Carry-LX/MemCode/blob/7a7257b53a396cd3b7a500977e94f8d27976e6f4/vqvae_training/train_vqvae.py) slides a two-turn window over each conversation. Here’s how one invented dialogue becomes two training examples.

```text
A   Are you taking the train?
B   Yes, the six o’clock one.
C   Which platform?
D   Platform four.

Input A + B  →  predict C
Input B + C  →  predict D
```

The loss combines the error in predicting the reply with a term for mapping vectors to codes. The code count answers a different question. How many distinct entries did the model select for the non-padding tokens in this batch?

Was the model starting to rely on just a handful of codes? Each row reports the last batch of that update, and the batches contain different dialogues. Shorter conversations alone give the model fewer chances to use distinct codes. I couldn’t diagnose codebook collapse from those counts.

**My next experiment would hold the conversations fixed.** I’d run the same validation dialogues through several checkpoints, count how often each code appears and compare validation loss. If a few codes dominate across the same inputs while validation loss stalls, I’d investigate the codebook before spending more GPU time.

### How far did the pilot actually get?

The last CSV row has two seemingly conflicting numbers, `step=199` and `global_step=100`. The first counts batches from zero. The second counts completed optimizer updates. The loop processes 16 dialogue pairs at a time and accumulates gradients over two batches before clipping the gradient norm to 1.0 and calling AdamW.

That works out to 200 batches, or **3,200 training pairs**. The 11,118 DailyDialog conversations yielded 64,934 pairs, so the pilot saw just under 5% of one epoch. The published loop schedules ten epochs.

That also explains the tiny learning rate in the last row. The loop spends the first 10% of the schedule warming up toward `1e-4` for T5 and `1e-3` for the other parameters, then applies cosine decay. At update 100, T5 had reached about 5% of its target rate.

The A100 took 40.27 seconds to go from update 10 to 100, or **2.23 updates per second**. That’s a useful comparison for another run of this loop. It leaves out queueing, image setup, downloads, codebook initialization and the first ten updates.

I could show that the optimizer advanced and that the worker saved weights. The [paper’s Table 2](https://arxiv.org/html/2610.19472#S4.T2) asks whether MemCode answers questions more accurately than Full Text and LightMem. That still requires training and evaluating the methods under the same protocol. The pilot left that question open.

## Why I moved work from Lor to Modal

Lor let me submit an image and a command to a GPU queue. I could see B300s listed in US East, yet my organization had no queue there. On other clusters my job was accepted and waited for capacity. Those two situations called for different decisions. Waiting could help with capacity. It couldn’t give me queue access.

I also made a timing mistake. I started a cancellation timer when I submitted the Fast KVzip benchmark. The job spent much of that window waiting. By the time the timer fired, the GPUs were finally producing measurements.

On later attempts I gave the scheduler five minutes to place a worker before trying another cluster. That was a choice for the hackathon deadline. I’d wait longer for a scarce GPU if I had the time. I set a separate limit on how long the worker could run once its command started.

### How I knew which three measurements to rerun

Fast KVzip benchmarks inference at different levels of key-value cache retention. I had 100 contexts, two methods and four retention ratios. That made 800 independent measurements, each covering five questions. When I switched to Modal, Lor had already produced 129 usable results.

| Stopping point | New measurements | Still missing |
| --- | ---: | ---: |
| Lor H100 runs | 129 | 671 |
| First Modal pause | 327 | 344 |
| Next two Modal runs | 341 | 3 |
| Final H100 worker | 3 | 0 |

At 797 out of 800, a progress bar would have told me I was nearly done. To launch the last job, I needed to know **which three were missing**.

I’d saved each result under `(repeat, context, method, ratio)`. Subtracting the verified IDs from the planned set left these three inputs for the [Modal runner](https://huggingface.co/spaces/binzhango/neurips-2026-fastkvzip-reproduction/blob/d65ace24ec370f2b372eb2937dd72791a4402475/reproduction/papers/2601.17668/modal_resume.py).

```text
(0, 95, kvzip, 0.4)
(0, 96, kvzip, 0.4)
(0, 98, kvzip, 0.4)
```

One H100 finished those three. I could then check all [4,000 answers](https://huggingface.co/datasets/binzhango/neurips-2026-fastkvzip-measurements). Three baseline accuracies still differed from the paper, but I knew the gaps came from the measured results rather than missing work.

For this evaluation, I could move a list of unfinished inputs to another provider and keep the same H100 hardware, model and data revisions. Moving a training job at update 100 would have required a way to reconstruct the state needed for update 101.

## Deploy and monitor a GPU job on Lor

The two examples below are independent. Use this one to check GPU placement and gradient updates on Lor, or [run the MemCode pilot on Modal](#run-the-memcode-pilot-on-modal). Both launch commands can incur charges.

I used SSH to prepare files on my Lor computer. To request a GPU worker and get a job ID I could track in [Lor Compute Jobs](https://lor.mirendil.dev/compute/allocations), I used `lor compute create`.

### Check the queue and the cost

Use Bash with the Lor CLI, `jq` and `uuidgen` installed. Sign in with `lor login` if needed. Start with a read-only inventory check.

```bash
lor compute clusters --gpu-models H100 --tier preemptible --table
lor compute clusters --gpu-models H100 |
  jq -r '.clusters[] | [.cluster_id, (.queue.queue_name // "NO QUEUE")] | @tsv'
```

Use the first command to compare node sizes and prices. The second pairs each cluster ID with your organization’s queue. Skip rows marked `NO QUEUE`.

:::caution[Check the whole node before submitting]
On Lor, my organization paid for the whole node while it held GPUs there. Running a single GPU alone on an eight-GPU node for 15 minutes would cost two GPU-hours. Check the node size, tier and estimate before approving a job.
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

Lor’s `--max-runtime-seconds` applies to each attempt once its command starts. Preemption can still trigger another attempt with `--max-restarts 0`.

To cancel, run `lor compute stop --job-id "$JOB_ID" --request-key "$(uuidgen)"`. Repeat the status check until the job is terminal and the allocation is released. Check metered spend across attempts before starting another one.

## Run the MemCode pilot on Modal

When the MemCode job waited on Lor without getting a GPU, I reused the training loop inside a Modal function. The [submitted pilot](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/tree/c4daa835f30a3a46ddf28a8de813eda5d146adbb) pins the DailyDialog and T5-base revisions and seeds Python and PyTorch with `20261201`.

### Prepare the image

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

### Verify the checkpoint independently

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

My [public receipt](https://huggingface.co/spaces/binzhango/neurips-2026-memcode-reproduction/blob/c4daa835f30a3a46ddf28a8de813eda5d146adbb/results/modal-v10/checkpoint.json) records 914,576,946 bytes. The weights stayed in the private Volume. This check catches a damaged download or missing metric rows.

## Takeaways

- **Check before retrying.** Lor accepted my job before assigning a GPU. Modal saved my weights before the client failed.
- **Read loss in context.** Loss fell during warmup, less than 5% into one epoch. Answer accuracy was still unknown.
- **Test a restart early.** I’d restore update 10 on a fresh worker and compare update 11 against an uninterrupted run using the same batches.
- **Save each result by ID.** At 797 of 800 measurements, I knew exactly which three to rerun.
