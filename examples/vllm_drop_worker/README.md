# Dropping vLLM's GPU worker at pause

On Baseten's MPS daemon the capture cannot hold a process that is an MPS client,
so vLLM's GPU worker has to exit before the capture and start again after it.
This example does that with the public snapshot API only:

- `vllm.CustomRelease` (`DropWorker`) replaces the built-in sleep release. The
  adapter still gates requests and waits for running ones around it.
- `snapshot.pause_time_left()` bounds what pause does after the drop.
- `snapshot.Standby` keeps a process with the worker's imports in the capture,
  so the respawned worker is forked from it instead of importing torch and vLLM
  again. Without it the worker starts as vLLM starts it.
- `snapshot.leave_mps()` and `snapshot.mps_client()` keep every process but the
  worker off the MPS daemon. `gpu_facts.py` keeps the API server, the engine
  core and the standby from initialising CUDA while they import flashinfer.

Run vLLM through `start.py` with the arguments of `vllm serve`, from this
directory, with tensor parallel size 1:

    python start.py Qwen/Qwen3-8B

Several vLLM servers in one container, such as one per model on a GPU shared
through MPS, each run through `start.py` with their own `--port`. Set
`SNAPSHOT_ENGINE_COUNT` to their number, so each serves its own hook socket and
Baseten pauses and resumes them together.
