# Ascend Qwen3.8-27B

Community vLLM-Ascend PP4 snapshot for Qwen3.8-27B with FP16 and MTP K=1. The source includes the vLLM core and Ascend plugin used in the test.

| TTFT | TPOT | Decode | Drafts accepted |
| --- | --- | --- | --- |
| 638.27 ms | 84.10 ms/token | 11.89 token/s | 246/318 |

Measured with one warmup, nine serial HTTP streaming requests and 64 output tokens per request. See [benchmark summary](benchmark-summary.json).

## Run on Ascend

Use an aarch64 Linux environment with a compatible Ascend driver, CANN and ATB. The test runtime used Python 3.11, Torch 2.5.1, torch-npu 2.5.1, Transformers 5.11.0 and NumPy 1.26.4. Set up the Python runtime and Ascend dependencies using matching versions. Use the vLLM core in core/ and the Ascend plugin in this checkout. See the [community build notes](https://github.com/shirwy/vllm-ascend-910a).

Install the aarch64 ascend910a_extras Python extension and its matching OPP. Build instructions are available in the [Ascend operator repository](https://github.com/shirwy/ascend-ops).

    export CANN_SET_ENV=/path/to/ascend-toolkit/set_env.sh
    export ATB_SET_ENV=/path/to/atb/set_env.sh
    export MODEL_DIR=/path/to/model
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    bash serve.sh

The launcher binds to localhost. Run the server on four available cards. The portable launcher has been checked for shell syntax. Its hardware execution is pending.

## Upstream

This snapshot includes [vLLM](https://github.com/vllm-project/vllm) and the [community Ascend fork](https://github.com/shirwy/vllm-ascend-910a). See [LICENSE](LICENSE) and [the vLLM core license](core/LICENSE).
