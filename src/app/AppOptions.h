#pragma once

#include <string>

namespace mdojo {

struct AppOptions {
    int         maxFrames   = 0;        // 0 = run until window close
    int         screenshotFrame = 0;    // >0: capture that frame to screenshotPath
    bool        enableXR    = false;    // OpenXR deferred — desktop preview is the focus
    bool        basicGame   = false;    // mouse/keyboard play instead of scripted mock
    bool        metaImmortal = false;   // run the MeTaImmOrTaL combat levels
    bool        wellness    = false;    // run the FlowGuideMode movement-wellness session
    bool        record      = true;     // write a binary session file
    bool        mute        = false;    // disable audio (force the null sink)
    bool        noVsync     = false;    // uncapped present (profiling/capture)
    bool        showHelp    = false;
    bool        preflightAssets = false; // validate assets and exit before renderer startup
    std::string preflightReportPath;      // optional JSON report; also enables preflight
    bool        replayOnce = false;     // with replayPath, exit after the final frame
    std::string replayPath;             // read-only .mdojoxr frame source
    std::string level       = "1";      // MeTaImmOrTaL start level: 1 | 2 | survival
    std::string quality;                 // render tier preset (basic|mobile|standard|high|ultra);
                                         // empty = keep the engine default (standard)

    // ── Procedural visual kit (render/DojoScene.h DojoVisualConfig) ──
    bool visualGlow     = true;   // --no-glow: energy-grout seam glow
    bool visualLed      = true;   // --no-led: retrofuturism LED light bars
    bool visualStars    = true;   // --no-stars / --stars=0: starfield background
    int  starCount      = 1500;   // --stars=N
    bool visualNebula   = true;   // --no-nebula / --nebula=0: nebula clouds
    int  nebulaCount    = 5;      // --nebula=N
    bool animatedDojo   = false;  // --animated-dojo: pulse the glow + LED bars over time
    bool proceduralRoom = false;  // --procedural-room: skip the glb, build a procedural shell

    std::string sessionDir  = "sessions";
    std::string screenshotPath = "preview.ppm";
    std::string assetDir    = "assets";
    std::string roomAsset   = "assets/gltf/room01-complete.glb";
    std::string saberAsset  = "assets/gltf/obi_wans_light_saber.glb";
};

AppOptions parseOptions(int argc, char** argv);
void printUsage(const char* exeName);

}  // namespace mdojo
