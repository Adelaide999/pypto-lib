# DeepSeek V4.1 Flash A3

The default text-generation path runs two handwritten PyPTO programs on 16 A3
devices (DP4, TP4, EP16). Each program owns its layer schedule and calls the
phase-specific operators beside the forward entries. One request runs in one TP group.
All sixteen ranks participate in expert communication.

| | Prefill | Decode |
| --- | --- | --- |
| Distributed entry | `prefill_fwd.l3_prefill_fwd` binds rank-local slices and communication windows | `decode_fwd.l3_decode_fwd` binds Decode views, valid counts and windows |
| Per-rank schedule | `l2_prefill_fwd` iterates the requested layer range, normally 0 through 39 | `l2_decode_fwd` runs `decode_encoder` (0–19) and `decode_decoder` (20–39) |
| Attention | Explicit modes 0–5 select SWA, C2A full, C2A reuse, C1A reindex across history, C1A reindex using candidates, and C1A reuse | The encoder and decoder call Decode-specific SWA, C2A and C1A kernels |
| MoE | The compile-time MoE slab ranges from 64 to 2048 rows per TP rank. The graph routes to EP16, synchronizes dispatch and combine, and reuses its temporary slabs across rounds and layers | Graph-local expert dispatch and combine use the Decode valid counts and resident expert weights |
| Input | Prepared embedding and Engram rows, positions, page tables, weights and typed cache tensors | Hidden and pre-mix rows, metadata, weights and views of the same caches. Single-request generation compiles a 16-row input allocation per active rank. The general Decode artifact has 80 rows |

The L3 signatures expose 87 tensor parameters for Prefill and 74 for Decode.
Each phase has its own rank loop. Each rank owns 24 routed experts. Both
phases share the W8A8 checkpoint bank and seven mutable allocations per rank:
window KV payload and scales, compressed KV payload and scales, index payload
and scales, and compressor state. Decode flattens the source and page axes as
views of the Prefill allocations. The final active Prefill row supplies the
first generated token. Each subsequent token takes one Decode call.

## Compile and run

From the repository root, compile into fresh directories. Prefill capacity
must be a multiple of 16 in 16..8192. Both phases need the same history
capacity, including reserved output positions.

Pass `--checkpoint` when compiling ModelScope 1017 W8A8 exports. Their Q-A
and KV projections use BF16 weights and the checkpoint RMSNorm epsilon;
Q-B and expert projections remain INT8. Engram tables accept FP32 or E8M0
scales. The artifact manifest records the selected precision and rejects a
mismatched checkpoint. Recompile both graphs when changing checkpoint format.
Without a checkpoint, standalone compilation retains the original INT8 ABI.

```bash
model=models.deepseek_v4_1_flash_a3
python -m "$model.prefill_fwd" --compile-only --checkpoint "$CHECKPOINT" --capacity 128 \
  --context-capacity 256 --prepare-windows --output "$GRAPH_DIR/prefill"
python -m "$model.decode_fwd" --compile-only --checkpoint "$CHECKPOINT" \
  --decode-capacity 16 --context-capacity 256 --prepare-windows --output "$GRAPH_DIR/decode"
```

Run generation in a 16-device allocation. The driver checks the artifact
manifests, loads the checkpoint once per session, and prepares the tensor
inputs for each call.

```bash
python -m "$model.generate" --checkpoint "$CHECKPOINT" --devices "$TASK_DEVICE" \
  --graph-dir "$GRAPH_DIR" --tokens 42,43 --max-new-tokens 2 --ignore-eos \
  --output "$RUN_DIR"
```

Use `--prompt` for text or `--tokens-file` for a JSON array of token IDs.
Omit `--graph-dir` to compile both phases under a fresh `--output` directory.
Generation builds both programs with startup communication-window reservation. It
acquires the two 16-rank domains after loading the checkpoint and reports their
times in `window_reservation_seconds`. The first request then uses the retained
windows. For reusable generation artifacts, add `--prepare-windows` to both
`--compile-only` commands. Standalone compilation defaults to the tensor-only ABI.
`generation/tokens.json` holds the generated IDs. `--dump-logits` saves the
vocabulary vector for each emitted token.

Running `python -m models.deepseek_v4_1_flash_a3.prefill_fwd -d 0` compares the
layer-20 replay gather against CPU indexing on one device. It covers layer ranges
starting at 0, 19 and 20. Pass `--compile-only` to compile the full forward graph.

For single-request greedy generation, the following switches are opt-in:

* `--sampled-id-only` reads the owner rank's sampled ID each step. Reference
  checks, cache audits and `--dump-logits` still read the full vocabulary.
* `--resident-decode-inputs` seeds all ranks on the first Decode step, then
  uploads only the active TP group's changing input spans.
* `--device-decode-step` enables both options above and advances positions and
  cache coordinates on the device. Compile Decode with this flag and
  `--prepare-windows --decode-capacity 16`, then pass the flag to `generate`.
  It requires DP4/TP4 and one request slot. Auto-compilation via `generate`
  selects the matching graph. Prefill uses the ordinary graph.
* With device positions enabled, `--single-token-host-rows` reuses CPU Engram
  history and stages one shared copy of the active ranks' token input prefix.

For the bundled 8192-token replay, build Prefill with `--capacity 8192`
and `--prefill-moe-slab-rows 2048`, Decode with `--decode-capacity 16`, and both
programs with `--context-capacity 8200`. Run the compiled pair with

```bash
python -m "$model.prefill_fwd" --checkpoint "$CHECKPOINT" --devices "$TASK_DEVICE" \
  --runtime-dir "$GRAPH_DIR/prefill" --decode-runtime-dir "$GRAPH_DIR/decode" \
  --input-ids-json models/deepseek_v4_1_flash_a3/input_ids.json \
  --prefill-moe-slab-rows 2048 --chunk-size 8192 --max-new-tokens 8 --ignore-eos --output "$RUN_DIR"
```

## Validate logits

The accuracy collector uses the same Prefill and Decode entry points as generation.
It feeds the prepared trace token into each Decode step and records full-vocabulary
FP32 logits. See the [fixed-trace comparison](../../docs/models/deepseek_v4_1_flash_a3/accuracy.md)
and the [module map](MODULE_ALIGNMENT.md).

## Packed request execution

Compile both phases with the same `--request-slots-per-dp` and `--context-capacity`.
Eight slots per DP owner accommodate 32 live requests across DP4. The token
capacity bounds each dispatch on each owner. Cache allocations reserve the
configured context for every slot. Choose a context and slot count that fit
on every rank.

Use `packed.open_packed_session` with a matched graph pair, the resident
checkpoint weights and HostEngram. One worker thread owns the session.
The caller chooses the phase, DP owners and request set for each dispatch.
For ModelScope exports, call `checkpoint_format.configure(checkpoint_path)`
before importing `config`, `driver`, or model kernels. The executable
forward, generation, and reference entries select the format automatically
from `--checkpoint`.

```python
a = session.admit("a", dp=0, prompt_length=3)
b = session.admit("b", dp=0, prompt_length=2)
first = session.advance_batch("prefill", [(a, [11, 12]), (b, [21, 22])])
tail = session.advance_batch("prefill", [(a, [13])])
next_rows = session.advance_batch("decode", [
    (b, [int(first[b].argmax())]), (a, [int(tail[a].argmax())]),
])
session.release(a)
session.release(b)
```

Outputs are full-vocabulary logits keyed by the original session-local handle.
An intermediate prompt chunk yields no logits for that request. Omitted
requests retain their pages and history. Release a finished or cancelled
request after its dispatch returns. Reusing its ID creates a new handle.
After a device or reset failure, close the session.

For continuous batching, `batch.BatchScheduler` accepts a `PackedSession` and
redistributes unused Prefill capacity among requests on the same DP group.

## DSpark on A3

The serial DSpark entry uses the 1017 checkpoint's three `mtp.*` layers with
128 experts and top-3 routing. The target remains DP4/TP4/EP16 with 384 experts
and top-6 routing. It supports one global request, greedy selection, five draft
tokens per round, and ordinary target Decode capacity 16. Device-managed Decode
positions and the packed serving API are separate execution modes.

Select the checkpoint before importing any model kernels. With the project
Python/CANN environment active, compile the graphs and native binaries on CPU
before requesting devices. The large Prefill orchestration can exceed the
compiler's default 900-second timeout. Use a fresh output directory:

```bash
export CHECKPOINT=checkpoints/DeepSeek-V4.1-Flash-1017-w8a8
export PYPTO_COMPILER_TIMEOUT=3600
python - <<'PYTHON'
import os
from pathlib import Path
from models.deepseek_v4_1_flash_a3.checkpoint_format import configure
checkpoint = Path(os.environ["CHECKPOINT"])
configure(checkpoint)
from models.deepseek_v4_1_flash_a3.driver import compile_generation_graphs
from models.deepseek_v4_1_flash_a3.dspark_runtime import compile_stages, stage_directories
from models.deepseek_v4_1_flash_a3.weights import Checkpoint
from pypto.ir.distributed_compiled_program import DistributedCompiledProgram
from pypto.runtime.distributed_runner import _assemble_chip_callables

root = Path("build_output/dspark-example")
root.mkdir(exist_ok=False)
compile_generation_graphs(
    root / "prefill", root / "decode", devices=",".join(map(str, range(16))),
    context=512, prefill_capacity=128, prefill_slab_rows=64, checkpoint=checkpoint,
)
weights = Checkpoint(checkpoint)
compile_stages(root / "dspark", weights, list(range(16)))
for path in [root / "prefill", root / "decode", *stage_directories(root / "dspark", weights)]:
    # Match the loader used by DistributedWorker; no device is constructed here.
    _assemble_chip_callables(DistributedCompiledProgram.from_dir(path))
PYTHON
```

The pinned runtime's `from_dir` path consumes its legacy binary cache. Preparing
only a `prebuilt/` directory does not populate that cache for these graphs.
Keep the generated `cache/` directories with the graph artifacts.

On shared machines, submit the following device execution through the site's
task queue and use its allocated device list:

```bash
python -m models.deepseek_v4_1_flash_a3.generate \
  --checkpoint "$CHECKPOINT" --devices "$TASK_DEVICE" \
  --prompt "Explain speculative decoding." --chunk-size 128 --max-new-tokens 32 \
  --dspark --graph-dir build_output/dspark-example \
  --dspark-graph-dir build_output/dspark-example/dspark \
  --result build_output/dspark-replay
```

Artifact loading checks source hashes, checkpoint metadata, precision, cache
layout, and topology. The output directory contains `answer.txt`, `tokens.json`,
and `result.json`.

`--dspark-check-baseline` executes the same request with sequential greedy
Decode and requires exact output token IDs in every replay. Add
`--warmup-requests 5 --measured-requests 10` to warm both paths and collect
separate latency samples in one resident session. The order alternates between
normal Decode and DSpark. Cache resets and the other mode's execution are outside
each request's timing. Reports include host page faults, storage read bytes,
and Engram row-cache hits and misses for every request. Check these counters
and the latency samples before treating the measured requests as warm.

Engram retains up to 32768 dequantized rows per layer in a bounded CPU cache;
file mappings use random-access advice. DSpark inputs and readback tensors use
shared allocations registered before the worker starts. Inputs are uploaded as
contiguous rank images through a reusable thread pool.

`--dspark-validate-drafter` compares
the first complete three-layer drafter call with the CPU W8A8 reference and
reports the difference between the stored FP32 head and the BF16 runtime head.
The drafter check adds CPU reference work to request wall time. Run without
`--dspark-validate-drafter` when measuring performance.
Without these flags, the result records execution without claiming numerical
acceptance. Reports include the accepted length of every round, draft and target
IDs, confidence, per-stage host wall times, and observed HBM occupancy.

Target verification can be checked separately with `--dspark-validate-target`
in place of `--dspark`. It forces accepted lengths 0 through 5, compares logits
with sequential Decode, and checks the next step after rejecting a suffix.
Operator checks live in their owning modules:

```bash
python -m models.deepseek_v4_1_flash_a3.dspark_state
python -m models.deepseek_v4_1_flash_a3.dspark_taps --sim
python -m models.deepseek_v4_1_flash_a3.dspark_attention --sim
python -m models.deepseek_v4_1_flash_a3.dspark_context --checkpoint "$CHECKPOINT" --sim
python -m models.deepseek_v4_1_flash_a3.dspark_markov --checkpoint "$CHECKPOINT" --sim
python -m models.deepseek_v4_1_flash_a3.gate --checkpoint "$CHECKPOINT" --drafter --sim
```

The simulator requires a runtime built for `a2a3sim`. Target taps are the FP32
mean of four HC streams before layers 37, 38, and 39, rounded to BF16. Only
committed taps enter the private three-page BF16 drafter KV cache. Host acceptance
rewinds logical positions and Engram history; the eight-entry C2A state ring
retains the predecessor needed after rejection. Near the output or context limit,
the entry uses single-token target Decode. The final emitted token remains the
pending anchor and has no committed KV row.
