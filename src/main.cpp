// mDojoXR — VR dojo serious-game runtime on mGFX.
//
// Entry point stays thin: parse CLI, hand off to DojoApp.

#include <cstdio>
#include <exception>
#include <filesystem>
#include <system_error>
#include <utility>

#include "app/AssetPreflightCommand.h"
#include "app/DojoApp.h"

namespace {

// mGFX loads shaders from cwd-relative `shaders/*.spv` (cooked into the
// build dir and symlinked next to the binary). When launched from another
// directory, rehome the process to the executable's directory so shaders,
// assets, and the default sessions/ dir resolve the same as `cd build`.
void rehomeToExecutableDir() {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::exists("shaders/mesh.vert.spv", ec)) return;

    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (ec) return;
    const fs::path exeDir = exe.parent_path();
    if (!fs::exists(exeDir / "shaders/mesh.vert.spv", ec)) return;

    fs::current_path(exeDir, ec);
    if (!ec) {
        std::printf("[mdojoxr] no shaders/ in cwd — running from %s\n",
                    exeDir.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) try {
    rehomeToExecutableDir();
    mdojo::AppOptions options = mdojo::parseOptions(argc, argv);
    if (options.showHelp) {
        mdojo::printUsage(argv[0]);
        return 0;
    }
    if (options.preflightAssets) {
        return mdojo::runAssetPreflightCommand(options);
    }
    mdojo::DojoApp app(std::move(options));
    return app.run();
}
catch (const std::exception& e) {
    std::fprintf(stderr, "[mdojoxr] fatal: %s\n", e.what());
    return 1;
}
