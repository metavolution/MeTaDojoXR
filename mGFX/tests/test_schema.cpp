#include "mgfx/pbr/RenderSchemaValidator.h"
#include <iostream>
#include <exception>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <shader_dir> <spv_dir>\n";
        return 1;
    }
    try {
        mgfx::pbr::validateShaderContractOrThrow(argv[1], argv[2]);
        std::cout << "All schema parity tests passed.\n";
    } catch (const std::exception& e) {
        std::cerr << "Validation failed: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
