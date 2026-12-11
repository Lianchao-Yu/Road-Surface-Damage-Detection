#pragma once

#include <cstdint>
#include <cstdio>

#ifdef RD_WITH_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace rd::detail {

/// Scoped NVTX range with a frame id in the label.
/// When RD_WITH_NVTX is not defined this becomes a no-op.
class NvtxRange {
public:
    NvtxRange(const char* stage, std::uint64_t frame_id) {
#ifdef RD_WITH_NVTX
        char name[96];
        std::snprintf(name, sizeof(name), "%s frame=%llu", stage,
                      static_cast<unsigned long long>(frame_id));
        nvtxRangePushA(name);
#else
        (void)stage;
        (void)frame_id;
#endif
    }

    ~NvtxRange() {
#ifdef RD_WITH_NVTX
        nvtxRangePop();
#endif
    }

    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace rd::detail
