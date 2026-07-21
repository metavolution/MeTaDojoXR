#pragma once

// makeAudioEngine — the one place that maps options to a concrete audio backend,
// mirroring makeGameSystem. It depends on the app layer (AppOptions) so
// AudioEngine.h can stay app-agnostic. DojoApp calls it once and then only ever
// talks to the abstract AudioEngine.
//
// Policy: honour --mute, else try the platform backend (MiniaudioEngine today);
// if it is muted, not compiled, or the device won't open, return a started
// NullAudioEngine so the caller never has to branch on "is there audio?".

#include <memory>

#include "app/AppOptions.h"
#include "audio/AudioEngine.h"

namespace mdojo::audio {

std::unique_ptr<AudioEngine> makeAudioEngine(const AppOptions& options);

}  // namespace mdojo::audio
