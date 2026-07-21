#include "app/AssetPreflightCommand.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "app/SceneAssetSelection.h"
#include "assets/DojoAssetPlacement.h"
#include "assets/DojoAssetPreflight.h"

namespace mdojo {

namespace {

bool isUsablePreflightResult(const AssetPreflightResult& result) {
    return result.exists && result.loaded && result.summary.hasBounds &&
           isRenderableAssetSummary(result.summary);
}

std::string jsonEscape(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (const unsigned char c : value) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                static constexpr char kHex[] = "0123456789abcdef";
                out += "\\u00";
                out += kHex[c >> 4];
                out += kHex[c & 0x0f];
            } else {
                out += static_cast<char>(c);
            }
        }
    }
    return out;
}

void writeJsonAsset(std::ostream& out, const char* role,
                    const AssetPreflightResult& result, bool selected, bool ok) {
    const AssetCpuSummary& s = result.summary;
    out << "{\"role\":\"" << role << "\",\"selected\":"
        << (selected ? "true" : "false")
        << ",\"ok\":" << (ok ? "true" : "false")
        << ",\"path\":\"" << jsonEscape(s.sourcePath) << "\""
        << ",\"objects\":" << s.objectCount
        << ",\"meshes\":" << s.meshCount
        << ",\"materials\":" << s.materialCount
        << ",\"textures\":" << s.textureCount
        << ",\"triangles\":" << s.triangleCount
        << ",\"hasBounds\":" << (s.hasBounds ? "true" : "false")
        << ",\"diagnostics\":[";
    for (size_t i = 0; i < result.diagnostics.size(); ++i) {
        if (i) out << ',';
        out << '"' << jsonEscape(result.diagnostics[i]) << '"';
    }
    out << "]}";
}

bool writePreflightReport(const std::string& path, bool proceduralRoom,
                          const AssetPreflightResult* room,
                          const AssetPreflightResult& saber,
                          bool roomOk, bool saberOk) {
    namespace fs = std::filesystem;
    const fs::path reportPath(path);
    std::error_code ec;
    if (!reportPath.parent_path().empty()) {
        fs::create_directories(reportPath.parent_path(), ec);
        if (ec) {
            std::fprintf(stderr, "[mdojoxr::preflight] FAILED: cannot create report directory for %s: %s\n",
                         path.c_str(), ec.message().c_str());
            return false;
        }
    }
    std::ofstream out(reportPath, std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[mdojoxr::preflight] FAILED: cannot write report %s\n", path.c_str());
        return false;
    }
    out << "{\"schema\":\"mdojoxr.assetPreflight.v1\""
        << ",\"ok\":" << (roomOk && saberOk ? "true" : "false")
        << ",\"proceduralRoom\":" << (proceduralRoom ? "true" : "false")
        << ",\"assets\":[";
    if (room) {
        writeJsonAsset(out, "room", *room, true, roomOk);
    } else {
        // Keep every role structurally identical for external tools. A skipped
        // room is a successful selected-scene decision, not a failed asset;
        // its empty summary deliberately makes all asset metrics zero.
        AssetPreflightResult skippedRoom;
        skippedRoom.diagnostics.push_back("procedural room selected");
        writeJsonAsset(out, "room", skippedRoom, false, true);
    }
    out << ',';
    writeJsonAsset(out, "saber", saber, true, saberOk);
    out << "]}\n";
    if (!out) {
        std::fprintf(stderr, "[mdojoxr::preflight] FAILED: incomplete report %s\n", path.c_str());
        return false;
    }
    std::printf("[mdojoxr::preflight] wrote JSON report: %s\n", path.c_str());
    return true;
}

bool printPreflightResult(const char* label,
                          const AssetPreflightResult& result,
                          float previewHalfExtent) {
    const auto& s = result.summary;
    if (!result.exists || !result.loaded) {
        std::fprintf(stderr, "[mdojoxr::preflight] %s FAILED: %s\n",
                     label, s.sourcePath.c_str());
        for (const auto& diagnostic : result.diagnostics) {
            std::fprintf(stderr, "[mdojoxr::preflight]   %s\n", diagnostic.c_str());
        }
        return false;
    }

    std::printf("[mdojoxr::preflight] %s OK: %s\n", label, s.sourcePath.c_str());
    std::printf("[mdojoxr::preflight]   %zu objects / %zu meshes / %zu materials / %zu textures / %zu tris\n",
                s.objectCount, s.meshCount, s.materialCount, s.textureCount, s.triangleCount);
    if (s.hasBounds) {
        const mgfx::math::vec3 centre = (s.aabbMin + s.aabbMax) * 0.5f;
        const mgfx::math::vec3 ext = (s.aabbMax - s.aabbMin) * 0.5f;
        std::printf("[mdojoxr::preflight]   bounds centre=(%.3f, %.3f, %.3f) "
                    "halfExtent=(%.3f, %.3f, %.3f)\n",
                    centre.x, centre.y, centre.z, ext.x, ext.y, ext.z);
        const AssetFloorPlacementPlan placement =
            planAssetOnFloor(s, mgfx::math::vec3(0.0f), previewHalfExtent);
        std::printf("[mdojoxr::preflight]   preview fit scale=%.5f targetHalfExtent=%.3f\n",
                    placement.uniformScale, previewHalfExtent);
    } else {
        std::fprintf(stderr, "[mdojoxr::preflight]   no mesh bounds\n");
        return false;
    }

    if (!isUsablePreflightResult(result)) {
        std::fprintf(stderr,
                     "[mdojoxr::preflight]   asset is not renderable "
                     "(need bounds, mesh, triangles)\n");
        return false;
    }
    if (!hasTextureSources(s)) {
        std::printf("[mdojoxr::preflight]   asset has no texture sources\n");
    }
    std::fflush(stdout);
    return true;
}

}  // namespace

int runAssetPreflightCommand(const AppOptions& options) {
    const SceneAssetSelection sceneAssets = selectSceneAssets(options);
    // Match the runtime ownership exactly: --procedural-room passes no room
    // asset to DojoScene, whose procedural shell is then the selected scene
    // path. Preflight must validate only assets the selected path can adopt;
    // otherwise an intentionally unused/missing room blocks a valid
    // zero-asset-room preview before the renderer starts.
    bool roomOk = true;
    AssetPreflightResult room;
    const AssetPreflightResult* roomResult = nullptr;
    if (sceneAssets.usesProceduralRoom) {
        std::printf("[mdojoxr::preflight] room SKIPPED: procedural room selected\n");
    } else {
        room = preflightGltfAsset(sceneAssets.roomAssetPath);
        roomResult = &room;
        roomOk = printPreflightResult("room", room, 5.0f);
    }
    const AssetPreflightResult saber = preflightGltfAsset(sceneAssets.saberAssetPath);
    const bool saberOk = printPreflightResult("saber", saber, 0.14f);
    const bool reportOk = options.preflightReportPath.empty() ||
        writePreflightReport(options.preflightReportPath, sceneAssets.usesProceduralRoom,
                             roomResult, saber, roomOk, saberOk);
    return (roomOk && saberOk && reportOk) ? 0 : 1;
}

}  // namespace mdojo
