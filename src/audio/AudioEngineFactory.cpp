#include "audio/AudioEngineFactory.h"

#include "audio/MiniaudioEngine.h"

namespace mdojo::audio {

std::unique_ptr<AudioEngine> makeAudioEngine(const AppOptions& options) {
    if (!options.mute) {
        auto engine = std::make_unique<MiniaudioEngine>();
        if (engine->start()) return engine;
        // Muted, not compiled, or no device → fall through to the silent sink.
    }
    auto silent = std::make_unique<NullAudioEngine>();
    silent->start();
    return silent;
}

}  // namespace mdojo::audio
