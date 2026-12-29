// src/platform/cublas_library.cpp - BASALT_ROCM: loads libhipblas.so.3 and libhipblaslt.so.1 dynamically.
#include "basalt/platform/cublas_library.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-version.h>

#include <initializer_list>
#include <string>

#include "basalt/log.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/process.hpp"

#define BASALT_HIPBLAS_FUNCTIONS(X)                                                                                        \
    X(0, hipblasCreate, (hipblasHandle_t * handle), (handle))                                                              \
    X(0, hipblasDestroy, (hipblasHandle_t handle), (handle))                                                               \
    X(0, hipblasSetStream, (hipblasHandle_t handle, hipStream_t streamId), (handle, streamId))                             \
    X(0, hipblasSetWorkspace, (hipblasHandle_t handle, void* workspace, size_t workspaceSizeInBytes),                      \
      (handle, workspace, workspaceSizeInBytes))                                                                           \
    X(0, hipblasSetMathMode, (hipblasHandle_t handle, hipblasMath_t mode), (handle, mode))                                 \
    X(0, hipblasSgemm,                                                                                                     \
      (hipblasHandle_t handle, hipblasOperation_t transa, hipblasOperation_t transb, int m, int n, int k,                  \
       const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc),        \
      (handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc))                                              \
    X(0, hipblasGemmEx,                                                                                                    \
      (hipblasHandle_t handle, hipblasOperation_t transa, hipblasOperation_t transb, int m, int n, int k, const void* alpha, \
       const void* A, hipDataType Atype, int lda, const void* B, hipDataType Btype, int ldb, const void* beta, void* C,    \
       hipDataType Ctype, int ldc, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo),                              \
      (handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo))      \
    X(0, hipblasGemmStridedBatchedEx,                                                                                      \
      (hipblasHandle_t handle, hipblasOperation_t transa, hipblasOperation_t transb, int m, int n, int k, const void* alpha, \
       const void* A, hipDataType Atype, int lda, hipblasStride strideA, const void* B, hipDataType Btype, int ldb,        \
       hipblasStride strideB, const void* beta, void* C, hipDataType Ctype, int ldc, hipblasStride strideC,                \
       int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo),                                          \
      (handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc,        \
       strideC, batchCount, computeType, algo))                                                                            \
    X(1, hipblasLtCreate, (hipblasLtHandle_t * lightHandle), (lightHandle))                                                \
    X(1, hipblasLtDestroy, (hipblasLtHandle_t lightHandle), (lightHandle))                                                 \
    X(1, hipblasLtMatmul,                                                                                                  \
      (hipblasLtHandle_t lightHandle, hipblasLtMatmulDesc_t computeDesc, const void* alpha, const void* A,                 \
       hipblasLtMatrixLayout_t Adesc, const void* B, hipblasLtMatrixLayout_t Bdesc, const void* beta, const void* C,       \
       hipblasLtMatrixLayout_t Cdesc, void* D, hipblasLtMatrixLayout_t Ddesc, const hipblasLtMatmulAlgo_t* algo,           \
       void* workspace, size_t workspaceSizeInBytes, hipStream_t stream),                                                  \
      (lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace,                     \
       workspaceSizeInBytes, stream))                                                                                      \
    X(1, hipblasLtMatmulAlgoGetHeuristic,                                                                                  \
      (hipblasLtHandle_t lightHandle, hipblasLtMatmulDesc_t operationDesc, hipblasLtMatrixLayout_t Adesc,                  \
       hipblasLtMatrixLayout_t Bdesc, hipblasLtMatrixLayout_t Cdesc, hipblasLtMatrixLayout_t Ddesc,                        \
       hipblasLtMatmulPreference_t preference, int requestedAlgoCount,                                                     \
       hipblasLtMatmulHeuristicResult_t heuristicResultsArray[], int* returnAlgoCount),                                    \
      (lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference, requestedAlgoCount, heuristicResultsArray,      \
       returnAlgoCount))                                                                                                   \
    X(1, hipblasLtMatmulDescCreate,                                                                                        \
      (hipblasLtMatmulDesc_t * matmulDesc, hipblasComputeType_t computeType, hipDataType scaleType),                       \
      (matmulDesc, computeType, scaleType))                                                                                \
    X(1, hipblasLtMatmulDescSetAttribute,                                                                                  \
      (hipblasLtMatmulDesc_t matmulDesc, hipblasLtMatmulDescAttributes_t attr, const void* buf, size_t sizeInBytes),       \
      (matmulDesc, attr, buf, sizeInBytes))                                                                                \
    X(1, hipblasLtMatmulPreferenceCreate, (hipblasLtMatmulPreference_t * pref), (pref))                                    \
    X(1, hipblasLtMatmulPreferenceDestroy, (hipblasLtMatmulPreference_t pref), (pref))                                     \
    X(1, hipblasLtMatmulPreferenceSetAttribute,                                                                            \
      (hipblasLtMatmulPreference_t pref, hipblasLtMatmulPreferenceAttributes_t attr, const void* buf, size_t sizeInBytes), \
      (pref, attr, buf, sizeInBytes))                                                                                      \
    X(1, hipblasLtMatrixLayoutCreate,                                                                                      \
      (hipblasLtMatrixLayout_t * matLayout, hipDataType type, uint64_t rows, uint64_t cols, int64_t ld),                   \
      (matLayout, type, rows, cols, ld))                                                                                   \
    X(1, hipblasLtMatrixLayoutDestroy, (hipblasLtMatrixLayout_t matLayout), (matLayout))

namespace basalt::platform {
namespace {
struct Table {
#define BASALT_HIPBLAS_ENTRY(lib, name, params, args) hipblasStatus_t(*name) params = nullptr;
    BASALT_HIPBLAS_FUNCTIONS(BASALT_HIPBLAS_ENTRY)
#undef BASALT_HIPBLAS_ENTRY
};
struct Loaded {
    CublasLibrary info;
    Table table;
    DynLib libs[2];
};
Loaded load() {
    Loaded s;
    const std::string files[2] = { "libhipblas.so." + std::to_string(hipblasVersionMajor),
                                   "libhipblaslt.so." + std::to_string(HIPBLASLT_VERSION_MAJOR) };
    s.info.file = files[0];
    for (int i : { 1, 0 }) {
        s.libs[i] = DynLib::open_app(files[i]);
        if (!s.libs[i]) {
            s.info.problem = DynLib::open_error();
            return s;
        }
    }
#define BASALT_HIPBLAS_RESOLVE(lib, name, params, args)                                                                    \
    s.table.name = s.libs[lib].sym<decltype(s.table.name)>(#name);                                                         \
    if (s.table.name == nullptr) {                                                                                         \
        s.info.problem = files[lib] + " has no " #name ", which this Basalt calls";                                        \
        return s;                                                                                                          \
    }
    BASALT_HIPBLAS_FUNCTIONS(BASALT_HIPBLAS_RESOLVE)
#undef BASALT_HIPBLAS_RESOLVE
    s.info.path = s.libs[0].path();
    s.info.major = hipblasVersionMajor;
    s.info.minor = hipblasVersionMinor;
    s.info.patch = hipblasVersionPatch;
    s.info.loaded = true;
    return s;
}
const Loaded& state() {
    static const Loaded s = load();
    return s;
}
const Table& table() {
    const Loaded& s = state();
    if (!s.info.loaded) {
        basalt::log::error("basalt", "%s", cublas_missing_line(s.info).c_str());
        hard_exit(1);
    }
    return s.table;
}
}  // namespace

const CublasLibrary& cublas_library() { return state().info; }

std::string cublas_missing_line(const CublasLibrary& lib) {
    return "hipBLAS (" + lib.file + ") did not load (" + lib.problem + "): install ROCm hipblas/hipblaslt";
}
}  // namespace basalt::platform

extern "C" {
#define BASALT_HIPBLAS_FORWARD(lib, name, params, args)                                                                    \
    hipblasStatus_t name params { return basalt::platform::table().name args; }
BASALT_HIPBLAS_FUNCTIONS(BASALT_HIPBLAS_FORWARD)
#undef BASALT_HIPBLAS_FORWARD
}
