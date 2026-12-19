// Reuse the upstream registered-host alias fix without registering hcoplib's
// torch operator namespace a second time. Direct memcpy APIs stay in hcoplib.
#include <torch/extension.h>
#include "transfer.cu"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
// Generated from kvcacheio.py by setup.py; add new local APIs there.
#include "hpcc_exports.inc"
}
