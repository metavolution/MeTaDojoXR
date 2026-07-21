#pragma once

// makeGameSystem — the one place that maps CLI options to a concrete system.
//
// This is the wiring seam: it deliberately depends on the app layer
// (AppOptions), so gameplay/GameSystem.h can stay app-agnostic. DojoApp::run()
// calls this once and then drives the returned system purely through the
// GameSystem interface, so the frame loop never mentions a concrete mode.
//
// AppOptions models "which mode" as independent booleans (metaImmortal,
// wellness) because each is one self-contained CLI flag — that part is fine.
// What used to live only here was the *resolution* of those booleans into one
// choice, as an unlabelled if/else chain: correct as long as nobody ever set
// two of them at once, and silently wrong (one flag just vanishes) the moment
// they did. GameMode + resolveGameMode() make that resolution an explicit,
// named step with one conflict check, instead of leaving it implicit in
// branch order — the same reason CLI flags live in AppOptions.cpp's FlagRule
// table instead of a growing if/else chain.

#include <cstdio>
#include <memory>
#include <string>

#include "app/AppOptions.h"
#include "gameplay/GameSystem.h"
#include "gameplay/SimpleDojoMode.h"
#include "gameplay/immortal/MeTaImmOrTaLSystem.h"
#include "gameplay/wellness/FlowGuideMode.h"

namespace mdojo {

inline ImmortalLevel parseImmortalLevel(const std::string& level) {
    if (level == "2" || level == "buzzsaw")  return ImmortalLevel::Buzzsaw;
    if (level == "3" || level == "survival") return ImmortalLevel::Survival;
    return ImmortalLevel::Marksman;  // "1" and default
}

enum class GameMode {
    Basic,         // free-play dojo (SimpleDojoMode) — the default
    MetaImmortal,  // MeTaImmOrTaL combat campaign
    Wellness,      // FlowGuideMode movement-wellness session
};

// Resolves AppOptions' independent mode booleans to one GameMode. Precedence
// (MetaImmortal, then Wellness, then Basic) only matters when more than one
// is set, which is a usage mistake, not a supported combination — so unlike
// the silent old if/else chain, that case is reported instead of hidden.
inline GameMode resolveGameMode(const AppOptions& options) {
    if (options.metaImmortal && options.wellness) {
        std::fprintf(stderr,
            "[mdojoxr] --metaimmortal and --wellness are mutually exclusive; "
            "using --metaimmortal\n");
    }
    if (options.metaImmortal) return GameMode::MetaImmortal;
    if (options.wellness)     return GameMode::Wellness;
    return GameMode::Basic;
}

// `tuning` carries this run's cross-session adaptive bias (see
// GameSystem::SessionTuning); it is applied uniformly to whichever mode is
// chosen, so every mode opts into the same carry-over contract and a caller
// that omits it (default-neutral) gets the authored behaviour unchanged.
inline std::unique_ptr<GameSystem> makeGameSystem(const AppOptions& options,
                                                  const SessionTuning& tuning = {}) {
    std::unique_ptr<GameSystem> system;
    switch (resolveGameMode(options)) {
        case GameMode::MetaImmortal:
            system = std::make_unique<MeTaImmOrTaLSystem>(parseImmortalLevel(options.level));
            break;
        case GameMode::Wellness:
            system = std::make_unique<FlowGuideMode>();
            break;
        case GameMode::Basic:
            system = std::make_unique<SimpleDojoMode>();
            break;
    }
    system->setSessionTuning(tuning);
    return system;
}

}  // namespace mdojo
