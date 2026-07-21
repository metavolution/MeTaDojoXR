#include "mgfx/pbr/MaterialPack.h"
#include "mgfx/pbr/RenderSchema.h"
#include <iostream>
#include <cassert>

int main() {
    auto id = mgfx::pbr::identity();
    
    // Validate sentinel invariants
    assert(id.baseColorFactor.w == 1.0f);
    assert(id.mraoUnlit.x == 0.0f);
    assert(id.mraoUnlit.y == 1.0f);
    
    static_assert(sizeof(mgfx::pbr::PostProcessPushConstantBlock) == 64, "size");
    static_assert(sizeof(mgfx::pbr::PostProcessSettingsUBO) == 880, "size");
    
    std::cout << "MaterialPack math invariant tests passed.\n";
    return 0;
}
