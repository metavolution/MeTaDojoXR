#include "app/AppOptions.h"

#include <charconv>
#include <cstdio>
#include <system_error>
#include <string>
#include <string_view>

namespace mdojo {

namespace {

constexpr std::string_view kRoomAssetRel = "gltf/room01-complete.glb";
constexpr std::string_view kSaberAssetRel = "gltf/obi_wans_light_saber.glb";

bool startsWith(std::string_view value, std::string_view prefix) {
    return value.substr(0, prefix.size()) == prefix;
}

// Command-line values enter before any renderer/tracking setup, so reject
// malformed or overflowing counts here instead of letting atoi() silently
// turn them into zero. Keeping the previous value preserves left-to-right
// flag semantics: an invalid later override cannot disable a valid choice.
bool parseNonNegativeInt(std::string_view text, int& out, const char* flag) {
    int value = 0;
    const char* const first = text.data();
    const char* const last = first + text.size();
    const auto [end, error] = std::from_chars(first, last, value);
    if (error != std::errc{} || end != last || value < 0) {
        std::fprintf(stderr, "[mdojoxr] ignoring invalid %s value: %.*s\n",
                     flag, static_cast<int>(text.size()), text.data());
        return false;
    }
    out = value;
    return true;
}

std::string joinAssetPath(const std::string& root, std::string_view relative) {
    if (root.empty()) return std::string(relative);
    if (relative.empty()) return root;
    if (relative.front() == '/') return std::string(relative);
    if (root.back() == '/') return root + std::string(relative);
    return root + "/" + std::string(relative);
}

// Parse-time-only state: which asset paths the user set explicitly, so the
// post-loop default-fill (below) knows not to overwrite them. Kept out of
// AppOptions itself — it's a parsing detail, not part of the runtime contract.
struct ParseState {
    AppOptions& o;
    bool roomExplicit  = false;
    bool saberExplicit = false;
};

// One row = one flag's whole contract: how to match it, and what it does.
// `value` is the text after `=` for a prefix flag, or empty for an exact one
// — adding a new CLI flag is exactly one new row here, not a new branch
// threaded through a growing if/else chain (open/closed: extend by adding,
// never by editing existing rows).
using ApplyFn = void (*)(ParseState&, std::string_view value);

struct FlagRule {
    std::string_view flag;
    bool             isPrefix;
    ApplyFn          apply;
};

constexpr FlagRule kFlagRules[] = {
    {"--help", false, [](ParseState& s, std::string_view) { s.o.showHelp = true; }},
    {"-h", false, [](ParseState& s, std::string_view) { s.o.showHelp = true; }},
    {"--max-frames=", true,
     [](ParseState& s, std::string_view v) { parseNonNegativeInt(v, s.o.maxFrames, "--max-frames"); }},
    {"--screenshot=", true,
     [](ParseState& s, std::string_view v) { parseNonNegativeInt(v, s.o.screenshotFrame, "--screenshot"); }},
    {"--screenshot-path=", true,
     [](ParseState& s, std::string_view v) { s.o.screenshotPath = std::string(v); }},
    {"--replay=", true,
     [](ParseState& s, std::string_view v) {
         // Setting a replay source doubles as "don't also record" — see the
         // replay-exclusivity pass below for the rest of that contract.
         s.o.replayPath = std::string(v);
         s.o.record = false;
     }},
    {"--replay-once", false, [](ParseState& s, std::string_view) { s.o.replayOnce = true; }},
    {"--basic-game", false, [](ParseState& s, std::string_view) { s.o.basicGame = true; }},
    {"--metaimmortal", false, [](ParseState& s, std::string_view) { s.o.metaImmortal = true; }},
    {"--wellness", false, [](ParseState& s, std::string_view) { s.o.wellness = true; }},
    {"--level=", true,
     [](ParseState& s, std::string_view v) { s.o.level = std::string(v); }},
    {"--quality=", true,
     [](ParseState& s, std::string_view v) { s.o.quality = std::string(v); }},
    {"--no-glow", false, [](ParseState& s, std::string_view) { s.o.visualGlow = false; }},
    {"--no-led", false, [](ParseState& s, std::string_view) { s.o.visualLed = false; }},
    {"--no-stars", false, [](ParseState& s, std::string_view) { s.o.visualStars = false; }},
    {"--stars=", true,
     [](ParseState& s, std::string_view v) {
         int count = s.o.starCount;
         if (parseNonNegativeInt(v, count, "--stars")) {
             s.o.starCount = count;
             s.o.visualStars = count > 0;
         }
     }},
    {"--no-nebula", false, [](ParseState& s, std::string_view) { s.o.visualNebula = false; }},
    {"--nebula=", true,
     [](ParseState& s, std::string_view v) {
         int count = s.o.nebulaCount;
         if (parseNonNegativeInt(v, count, "--nebula")) {
             s.o.nebulaCount = count;
             s.o.visualNebula = count > 0;
         }
     }},
    {"--animated-dojo", false, [](ParseState& s, std::string_view) { s.o.animatedDojo = true; }},
    {"--procedural-room", false, [](ParseState& s, std::string_view) { s.o.proceduralRoom = true; }},
    {"--xr", false, [](ParseState& s, std::string_view) { s.o.enableXR = true; }},
    {"--no-xr", false, [](ParseState& s, std::string_view) { s.o.enableXR = false; }},
    {"--record", false, [](ParseState& s, std::string_view) { s.o.record = true; }},
    {"--no-record", false, [](ParseState& s, std::string_view) { s.o.record = false; }},
    {"--mute", false, [](ParseState& s, std::string_view) { s.o.mute = true; }},
    {"--no-audio", false, [](ParseState& s, std::string_view) { s.o.mute = true; }},
    {"--no-vsync", false, [](ParseState& s, std::string_view) { s.o.noVsync = true; }},
    {"--preflight-assets", false,
     [](ParseState& s, std::string_view) { s.o.preflightAssets = true; }},
    {"--preflight-report=", true,
     [](ParseState& s, std::string_view v) {
         if (v.empty()) {
             std::fprintf(stderr, "[mdojoxr] ignoring empty --preflight-report path\n");
             return;
         }
         s.o.preflightReportPath = std::string(v);
         s.o.preflightAssets = true;
     }},
    {"--session-dir=", true,
     [](ParseState& s, std::string_view v) { s.o.sessionDir = std::string(v); }},
    {"--asset-dir=", true,
     [](ParseState& s, std::string_view v) { s.o.assetDir = std::string(v); }},
    {"--room=", true,
     [](ParseState& s, std::string_view v) {
         s.o.roomAsset = std::string(v);
         s.roomExplicit = true;
     }},
    {"--saber=", true,
     [](ParseState& s, std::string_view v) {
         s.o.saberAsset = std::string(v);
         s.saberExplicit = true;
     }},
};

// Match one arg against the table; returns true and applies the rule on a
// hit, leaving `state` untouched on a miss so the caller can fall back to
// the "ignoring unknown arg" warning exactly as before.
bool applyFlag(std::string_view arg, ParseState& state) {
    for (const FlagRule& rule : kFlagRules) {
        if (rule.isPrefix ? startsWith(arg, rule.flag) : arg == rule.flag) {
            rule.apply(state, rule.isPrefix ? arg.substr(rule.flag.size()) : std::string_view{});
            return true;
        }
    }
    return false;
}

}  // namespace

AppOptions parseOptions(int argc, char** argv) {
    AppOptions o;
    ParseState state{o};
    for (int i = 1; i < argc; ++i) {
        if (!applyFlag(argv[i], state)) {
            std::fprintf(stderr, "[mdojoxr] ignoring unknown arg: %s\n", argv[i]);
        }
    }
    if (!state.roomExplicit) o.roomAsset = joinAssetPath(o.assetDir, kRoomAssetRel);
    if (!state.saberExplicit) o.saberAsset = joinAssetPath(o.assetDir, kSaberAssetRel);
    if (!o.replayPath.empty()) {
        // Replay is a read-only, source-exclusive mode: recorded frames are
        // already recorder truth, so do not mix them with live/desktop input
        // or create a second recording unless a later explicit feature adds it.
        o.enableXR = false;
        o.basicGame = false;
        o.record = false;
    }
    return o;
}

void printUsage(const char* exeName) {
    const char* name = (exeName && exeName[0]) ? exeName : "mdojoxr";
    std::printf(
        "usage: %s [options]\n"
        "\n"
        "desktop preview options:\n"
        "  --max-frames=N       exit after N frames (0 means run until window close)\n"
        "  --screenshot=N       capture frame N (1-based) to the screenshot path\n"
        "  --screenshot-path=P  output file for --screenshot (default preview.ppm)\n"
        "  --replay=PATH        replay verified tracking frames from a .mdojoxr file\n"
        "  --replay-once        with --replay, exit after the last verified frame\n"
        "  --asset-dir=DIR      base asset directory for default room/saber assets\n"
        "  --room=PATH          explicit room glTF/glB asset path\n"
        "  --saber=PATH         explicit saber glTF/glB asset path\n"
        "  --session-dir=DIR    output directory for .mdojoxr recordings\n"
        "  --preflight-assets   validate selected scene assets and exit before renderer startup\n"
        "  --preflight-report=P write the CPU-only preflight result as JSON to P and exit\n"
        "  --basic-game         play with mouse + keyboard (mouse aims the saber,\n"
        "                       LMB thrusts, MMB scripted swing, RMB guard/deflect,\n"
        "                       F raises the off-hand guard, WASD moves, Q/E fly\n"
        "                       down/up, ESC quits)\n"
        "  --metaimmortal       run the MeTaImmOrTaL combat campaign instead of\n"
        "                       basic free-play (L1 marksman -> L2 buzzsaw -> survival)\n"
        "  --level=N            MeTaImmOrTaL start stage: 1 (marksman), 2 (buzzsaw),\n"
        "                       or survival (default 1)\n"
        "  --quality=TIER       render preset: basic | mobile | standard | high | ultra\n"
        "                       (default standard; lower tiers trade fidelity for frame budget)\n"
        "  --procedural-room    skip the room glb and build a procedural shell (zero-asset dojo)\n"
        "  --animated-dojo      pulse the energy grout + LED bars over time (living dojo)\n"
        "  --no-glow            disable the hex-floor energy grout glow\n"
        "  --no-led             disable the retrofuturism LED light bars\n"
        "  --no-stars           disable the starfield background\n"
        "  --stars=N            starfield star count (0 disables; default 1500)\n"
        "  --no-nebula          disable the nebula clouds\n"
        "  --nebula=N           nebula cloud count (0 disables; default 5)\n"
        "  --wellness           run FlowGuideMode: a calm, non-combat reach/breath\n"
        "                       flow session (no drones, no failure state).\n"
        "                       Mutually exclusive with --metaimmortal\n"
        "  --record             enable binary session recording (default)\n"
        "  --no-record          disable binary session recording\n"
        "  --mute, --no-audio   disable combat audio tells (force the null sink)\n"
        "  --no-vsync           uncapped presentation (may tear) so frame stats\n"
        "                       measure render cost, not the vsync wait\n"
        "  --xr                 opt into tracking-only OpenXR session\n"
        "  --no-xr              force mock tracking (default)\n"
        "  -h, --help           print this help\n",
        name);
}

}  // namespace mdojo
