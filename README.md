# Qwen4-35B-A3B on one RTX 5090, with upstream vLLM

A recipe: it serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a single 32 GB RTX 5090 from Qwen's
own FP8 checkpoint and vLLM's own Qwen4 image, with nothing patched. The image and all 54 checkpoint files are pinned
by hash and checked before every start. The server runs as your user in a container with no capabilities, a read-only
image and no route out to any network, and has a smoke test that fails when something is wrong.

Measured on the 5090: 262 tok/s for one request, 651 tok/s across four, ~17,900 tok/s prefill, and room for about
488,000 tokens of KV cache.

## What it runs

| | |
|---|---|
| Model | `Qwen/Qwen4-35B-A3B-FP8` at commit `4d35041f` (Apache-2.0): 35B parameters with 3B active, a 20B-parameter n-gram embedding table, a one-layer MTP drafter, a vision tower |
| Engine | `vllm/vllm-openai:qwen4` (pushed 2026-12-04), pinned by index digest `sha256:63a160da…`; it reports vLLM `0.1.dev26393+gf247de72b`, torch 2.14.0+cu132 |
| GPU | one RTX 5090 (32 GB, SM120), 23 GiB of weights, the rest KV cache |
| Host | ~36 GiB of RAM for the container (the n-gram table lives in host memory), 60 GB of disk for the weights, ~10 GB download for the image |
| API | OpenAI-compatible, `http://172.31.91.2:8000/v1` (the container's own address, reachable from this machine only), model id `qwen4-35b-a3b` |

No vLLM release serves this model yet (the newest is v0.34.0), so the recipe uses the image vLLM's own
[Qwen4-35B-A3B recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) names. Its build commit `f247de72` is not in the
public `vllm-project/vllm` repository, so the source of this build cannot be read or compared with a release yet. The
digest pins the bytes; it does not make them reviewable.

## Quick start

```bash
git clone https://github.com/leo-dcfa/qwen4-35b-a3b-vllm-rtx5090 && cd qwen4-35b-a3b-vllm-rtx5090
./fetch.sh     # 60 GB into ~/models/Qwen4-35B-A3B-FP8-4d35041f, then checks every file
./start.sh     # pulls the image by digest, checks image and weights, starts, waits until it answers
./check.sh     # 9 checks; exit 1 if any fails
./stop.sh      # stops and removes the container, freeing the GPU
```

Needs Docker with the NVIDIA container toolkit, `curl`, `sha256sum` and `python3`. The first start takes ~3.5 minutes
(it compiles kernels); later starts ~2.5 minutes. To change a setting, put `KEY=value` in a `.env` file next to
`start.sh`, or set it for one run: `CONTEXT=131072 ./start.sh`.

## Fitting 32 GB

As shipped, the FP8 checkpoint needs about 37 GiB of GPU memory, and vLLM's recipe lists 48 GB as the minimum. Nearly
all of that is the routed experts: 40 layers of 256 experts each. `start.sh` passes

```
--quantization-config '{"moe":"mxfp4"}'
```

so vLLM re-quantizes those experts from block FP8 (8 bits a weight) to MXFP4 (4 bits a weight, one shared power-of-two
scale per 32 weights) as it loads each layer. Everything else stays as Qwen shipped it. The log says so: `Quantizing 40
layers of types: mlp.experts: 40 (from moe: mxfp4)`, then `Model loading took 23.06 GiB`. On this GPU vLLM runs the
MXFP4 experts with its Marlin kernels.

What this costs is not measured here. MXFP4 experts are not a format Qwen trained or published for this model, the
conversion is plain rounding with no calibration, and the FP8 original cannot be loaded on this card to compare
against. The smoke test's answers, tool calls and image reading are right, which shows the model works, not that it
matches FP8. If you need the checkpoint as published, this card is too small for it.

The 20.5 GB n-gram embedding table does not use GPU memory: vLLM keeps it in host RAM and looks rows up from there. It
is why the container holds ~36 GiB of host memory.

## Settings

Every setting is in [`recipe.env`](recipe.env) with what it does. The ones you are most likely to change:

| Setting | Default | |
|---|---|---|
| `CONTEXT` | `262144` | longest prompt + reply of one request. The model's own limit is 1,048,576 |
| `MAX_SEQS` | `4` | requests decoded at once; they share the KV cache's ~488K tokens |
| `KV_DTYPE` | `nvfp4` | the KV cache format the model was trained for; `fp8` or `auto` (bf16) hold fewer tokens |
| `DRAFT_K` | `3` | tokens the MTP drafter proposes a step; `0` turns drafting off |
| `VISION` | `on` | `off` serves text only and does not load the vision tower |
| `EGRESS` | `off` | `off`: a Docker network with no route out, the server at `NET_IP:8000`. `on`: Docker's default bridge and a port published on `BIND:PORT` |
| `NET_NAME`, `NET_SUBNET`, `NET_IP` | `qwen4-35b-a3b-net`, `172.31.91.0/24`, `172.31.91.2` | the network `start.sh` makes for `EGRESS=off`, and the server's address in it |
| `BIND`, `API_KEY_FILE` | `127.0.0.1`, none | used with `EGRESS=on`; any other address needs a key file |

### The server flags, one by one

| Flag | Why |
|---|---|
| no `--trust-remote-code` | the checkpoint's tokenizer and processor are Python files, and that flag would run any Python found in the model folder. `plugin/qwen4_local` holds copies of the three files the server needs (`start.sh` refuses to start if they differ from the checkpoint's); vLLM loads them as a plugin from a read-only mount, so no code from the model folder runs |
| `--quantization-config '{"moe":"mxfp4"}'` | see "Fitting 32 GB" |
| `--max-model-len`, `--max-num-seqs`, `--gpu-memory-utilization` | `CONTEXT`, `MAX_SEQS`, `GPU_UTIL` |
| `--kv-cache-dtype nvfp4` | Qwen trained the model with a quantized KV cache in this format, about 3.6x smaller than bf16 |
| `--attention-config.indexer_kv_dtype fp8` | the sparse-attention indexer keeps its own small cache; fp8 is the format vLLM's recipe pairs with nvfp4. Passed only when `KV_DTYPE=nvfp4` |
| `--enable-prefix-caching` | a prompt that starts like an earlier one reuses its cache |
| `--reasoning-parser qwen4` | moves `<think>…</think>` out of the answer into the `reasoning` field |
| `--enable-auto-tool-choice --tool-call-parser qwen4` | tool calls come back as `tool_calls`, not text |
| `--speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}` | the checkpoint's own drafter; the model checks its 3 proposals in one pass and keeps only its own output. About 2.3 tokens were accepted a step in the benchmark |
| `--language-model-only` | only with `VISION=off` |

vLLM's recipe also sets `VLLM_USE_RUST_FRONTEND=1` and `--disable-flashinfer-autotune`. This recipe uses neither: it
was built and measured on the Python frontend with autotune left on.

### Reasoning effort

Send `reasoning_effort` in the request: `xhigh`, `high` (the default), `low`, or `none` for no thinking. The chat
template's own word for the last one is `off`; vLLM maps `none` to it. `check.sh` asks at all four: `none` returned no
reasoning at all, the other three returned reasoning in its own field and none of it in the answer.

Qwen's suggested sampling: with thinking, `temperature=1.0, top_p=0.95, top_k=20` (the server's defaults, read from
the checkpoint); without, `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`.

## What makes it safe

Each line names the code that does it. A setting is called a setting.

- **The image is the pinned one.** `start.sh` pulls only by digest, then compares the sha256 of the image's layer list
  with `IMAGE_LAYERS_SHA256` and refuses a mismatch. Both hashes were read from Docker Hub's own manifest and config
  and matched against the pulled image.
- **The weights are the pinned ones.** `fetch.sh` downloads over HTTPS only from one commit and runs `sha256sum -c`
  over all 54 files, the Python files included. `start.sh` repeats the check whenever a file's path, size, inode,
  modify time or change time differs from the last verified start.
- **The server is not root and cannot become it.** `--user` is your uid, `--cap-drop ALL`, `no-new-privileges`
  (`docker inspect` on the running container: `user=1000:1000 capdrop=[ALL] secopt=[no-new-privileges]`,
  not privileged).
- **It does not share the host's memory segments.** A private 8 GiB `/dev/shm`, not `--ipc=host`.
- **It can write to one folder.** The image is read-only (`--read-only`) and so are the weights; the only
  writable mount is the kernel cache under `CACHE_DIR`, one folder per image. `/tmp` is a 2 GiB memory disk that
  is gone when the container stops. `--pids-limit 4096` caps how many processes it can start.
- **It has no route out, and nothing off the machine can reach it.** With `EGRESS=off` (the default) the
  container sits on a Docker network made with `--internal`: no gateway, no published port. Tested from inside
  the running container: a connection to a public address, to the LAN router and to this machine's other
  addresses all fail. This machine reaches the server at `http://NET_IP:8000`.
  One thing stays open: the container can reach services this machine listens on at **every** address (for
  example an SSH server on `0.0.0.0`), through the network's own gateway address. Closing that takes a host
  firewall rule, which needs root and is not part of this recipe.
- **Sharing it needs a key.** `EGRESS=on` publishes the port on `BIND=127.0.0.1`. Another address makes `start.sh`
  refuse unless `API_KEY_FILE` names a file of mode 600 or 400 with a key of 16+ characters.
  Tested: with a key, a request without it gets HTTP 401 and `check.sh`'s key check passes.
- **It is told not to phone out.** `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `VLLM_NO_USAGE_STATS`, `DO_NOT_TRACK`.
  These are settings the software honours; the wall is the network above. With `EGRESS=on` they are all there is.
- **The settings are data.** `common.sh` reads `.env` and `recipe.env` as text and never runs them, refuses unknown
  or repeated keys, prints every value taken from your environment, and checks the shape of each value that reaches
  the docker command.
- **`stop.sh` and a restart touch only this recipe's container**, found by its label.

What it does not do: review the image's code (see "What it runs"), or keep the checkpoint's Python files from running.

## Performance

RTX 5090, the defaults above, measured 2026-12-05 with thinking off (`reasoning_effort: none`), temperature 0.7, a
fixed panel of six prompts, token counts from the server's usage stats.

| | |
|---|---|
| One request, decode | 262 tok/s (median of 6; 222–327) |
| Four requests at once | 651 tok/s in total (median of 8 rounds of 4 streams; 164–247 a stream) |
| Prefill | 17,800 tok/s at 2.8K tokens, 17,900 tok/s at 21.5K (second run, kernels compiled) |
| Time to first token, short prompt | 20 ms |
| MTP tokens accepted a step | 2.3 of 3 |
| KV cache | 487,786 tokens (4.6 GiB) |
| Start | ~215 s the first time, ~155 s after |
| GPU memory in use | 30.0 of 32 GB |

The one-request figure is from the first benchmark run after a start. There is nothing to compare these with on this
card: the checkpoint as published does not fit, so there is no FP8 baseline. For scale, a vLLM contributor reported 32
tok/s for one request on a DGX Spark with the FP8 experts
([vllm#71760](https://github.com/vllm-project/vllm/pull/71760)).

## Limits

- The experts run in MXFP4, not the FP8 Qwen published, and the difference is unmeasured.
- The KV cache holds ~488K tokens in all. One request may use 262,144; two that long do not fit together, and vLLM
  then pauses one and recomputes it later.
- The host needs ~36 GiB of free RAM for the n-gram table. On a 64 GB machine that leaves little for anything else.
- One model on the card: stop whatever else uses the GPU first.
- The image is a pre-release build whose source is not public yet. Move the pin to a vLLM release when one serves
  this model.

## Updating the pins

### A new checkpoint commit

Set `MODEL_REV` (all 40 characters) and a new `MODEL_DIR` in `recipe.env`, then rebuild `SHA256SUMS`. A large file's
sha256 is Hugging Face's own LFS record. A small file is stored in git, whose ids are SHA-1, so it is downloaded and
hashed:

```bash
REPO=Qwen/Qwen4-35B-A3B-FP8 REV=<the new commit>
curl -fsS --proto '=https' "https://huggingface.co/api/models/$REPO/tree/$REV?recursive=true" -o tree.json
python3 -c 'import json; [print(f["lfs"]["oid"] + "  " + f["path"]) for f in json.load(open("tree.json")) if f.get("lfs")]' > lfs.txt
python3 -c 'import json; [print(f["path"]) for f in json.load(open("tree.json")) if f["type"] == "file" and not f.get("lfs") and f["path"] != ".gitattributes"]' |
  while read -r f; do curl -fsSL --proto '=https' "https://huggingface.co/$REPO/resolve/$REV/$f" | sha256sum | sed "s|-\$|$f|"; done > small.txt
LC_ALL=C sort -k2 lfs.txt small.txt > SHA256SUMS
rm tree.json lfs.txt small.txt
```

Read the diff of `SHA256SUMS`, above all the four `.py` files, and the model card's changes, then `./fetch.sh` and
`./start.sh`. Run against `4d35041f`, these commands produced this repo's `SHA256SUMS`.

### A new vLLM build

```bash
docker pull vllm/vllm-openai:<tag>
docker image inspect --format '{{index .RepoDigests 0}}' vllm/vllm-openai:<tag>     # IMAGE
docker image inspect --format '{{range .RootFS.Layers}}{{println .}}{{end}}' vllm/vllm-openai:<tag> \
  | grep . | sha256sum                                                                   # IMAGE_LAYERS_SHA256
```

Put both in `recipe.env`, start it, run `./check.sh`, and re-measure before trusting the numbers above.

## Files

| | |
|---|---|
| `recipe.env` | every setting, with what it does |
| `SHA256SUMS` | the checkpoint's 54 files and their sha256: the download list and the proof |
| `common.sh` | reads and checks the settings; sourced by the scripts |
| `fetch.sh` | downloads and checks the weights |
| `start.sh` | checks the image and weights, starts the container, waits |
| `stop.sh` | stops this recipe's container |
| `check.sh`, `tools/check.py` | the smoke test |

## License

Apache-2.0 for this repository. The model is Qwen's, under Apache-2.0; vLLM is Apache-2.0.
