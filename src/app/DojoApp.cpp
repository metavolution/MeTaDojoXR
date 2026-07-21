#include "app/DojoApp.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

#include "mgfx/Engine.h"

#include <GLFW/glfw3.h>

#include "app/FrameStats.h"
#include "app/SceneAssetSelection.h"
#include "audio/AudioEngineFactory.h"
#include "audio/CueAudio.h"
#include "gameplay/AchievementTracker.h"
#include "gameplay/GameSystem.h"
#include "gameplay/GameSystemFactory.h"
#include "movement/SessionGrade.h"
#include "persistence/SessionOutcome.h"
#include "training/TrainingFocus.h"
#include "render/DojoEnvironment.h"
#include "render/DojoGameplayDraw.h"
#include "render/DojoHud.h"
#include "render/DojoScene.h"
#include "render/DojoSceneLayout.h"
#include "render/ScreenshotWriter.h"
#include "tracking/DesktopInputState.h"
#include "tracking/TrackingPipeline.h"

// DojoApp::run() is the program's spine. It reads top-to-bottom as the
// architecture doc's pipeline, and each stage is a named component:
//
//   bring-up   Engine/window/swapchain, then DojoScene (assets/materials)
//   loop       1. capture   TrackingPipeline -> recorder truth
//              2. simulate  GameSystem seam  -> gameplay truth
//              3. present   render + HUD + audio, reading truth one-way
//   shutdown   writeSessionOutcome -> the four JSON sidecars
//
// The loop never names a concrete game mode, audio backend, or tracking
// source — those are all chosen once, up front, behind seams. That is what
// keeps this file small even as modes accumulate.

namespace mdojo {

namespace {

// Presentation-side input read for --basic-game: GLFW state is flattened
// into the windowing-agnostic DesktopInputState the tracking source eats.
// `width`/`height` are passed in (the swapchain extent) instead of calling
// glfwGetWindowSize here: on X11 that is a synchronous X-server round-trip
// (XGetWindowAttributes) that stalls 15-40ms whenever the compositor is
// busy — no window-system queries belong in the frame hot path.
DesktopInputState readDesktopInput(GLFWwindow* w, int width, int height) {
    DesktopInputState in;

    double cx = 0.0, cy = 0.0;
    glfwGetCursorPos(w, &cx, &cy);
    if (width > 0 && height > 0) {
        in.aimX = std::clamp(static_cast<float>(cx / width) * 2.0f - 1.0f, -1.0f, 1.0f);
        in.aimY = std::clamp(1.0f - static_cast<float>(cy / height) * 2.0f, -1.0f, 1.0f);
    }
    in.swing = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    in.autoSwing = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    in.block = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;

    const auto key = [w](int k) { return glfwGetKey(w, k) == GLFW_PRESS ? 1.0f : 0.0f; };
    in.moveX = key(GLFW_KEY_D) - key(GLFW_KEY_A);
    in.moveY = key(GLFW_KEY_E) - key(GLFW_KEY_Q);
    in.moveZ = key(GLFW_KEY_W) - key(GLFW_KEY_S);
    in.offHandGuard = key(GLFW_KEY_F) > 0.0f;

    if (glfwGetKey(w, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
        glfwSetWindowShouldClose(w, GLFW_TRUE);
    }
    return in;
}

// Delta-gate: true (and updates `last`) only when `value` differs from the
// last call — the standard low-noise pattern for per-frame debug console
// feedback (doc §6: keep log volume low in the frame loop, don't print every
// frame just because a value is *present*, only when it *moves*).
template <typename T>
bool changed(T& last, T value) {
    if (value == last) return false;
    last = value;
    return true;
}

// Startup banners: one line per mode/feature that wants to announce itself
// when active. Table-driven for the same reason AppOptions.cpp's FlagRule
// table replaced its own if/else chain: a new mode becomes one new row here,
// not a new branch threaded through run() — which is exactly the shape that
// let `--wellness` slip in earlier without ever getting a startup banner.
// `active` decides whether to print; `message` only runs when active, so it
// can safely build a string from option fields (e.g. the campaign level).
struct StartupBanner {
    bool (*active)(const AppOptions&);
    std::string (*message)(const AppOptions&);
};

constexpr StartupBanner kStartupBanners[] = {
    {[](const AppOptions& o) { return o.basicGame; },
     [](const AppOptions&) -> std::string {
         return "basic game: mouse aims the saber, LMB thrusts, "
                "MMB swings, RMB guards/deflects, WASD moves, "
                "Q/E fly down/up, ESC quits";
     }},
    // Gated on the *resolved* mode (not the raw booleans) so a startup banner
    // never claims a mode that a --metaimmortal/--wellness conflict actually
    // lost (see GameSystemFactory.h's resolveGameMode).
    {[](const AppOptions& o) { return resolveGameMode(o) == GameMode::MetaImmortal; },
     [](const AppOptions& o) -> std::string {
         return "MeTaImmOrTaL campaign (start level '" + o.level +
                "'): deflect, intercept, survive";
     }},
    {[](const AppOptions& o) { return resolveGameMode(o) == GameMode::Wellness; },
     [](const AppOptions&) -> std::string {
         return "wellness flow: guide the blade through each station in "
                "turn — no combat, no failure state";
     }},
};

void printStartupBanners(const AppOptions& options, const CareerProfile& career,
                         const FocusPlan& focusPlan, bool replayRun) {
    for (const StartupBanner& banner : kStartupBanners) {
        if (banner.active(options)) {
            std::printf("[mdojoxr] %s\n", banner.message(options).c_str());
        }
    }

    // Career greeting: progression persists across runs (career.json, written
    // at exit by SessionOutcome). Reading it here opens each session by
    // reminding the player where they left off and which movement dimension to
    // train next — the cross-session read-side of the vision's feedback loop,
    // closing what the exit-time career-best lines started. loadCareerProfile
    // is fault-tolerant: a first-ever run (or an absent/corrupt file) yields a
    // zero-session profile and this stays silent, so there is nothing to carry.
    if (career.sessionsPlayed > 0) {
        if (replayRun) {
            std::printf("[mdojoxr] career: review only — %u completed sessions, "
                        "best grade %u/5 stars, prior focus: %s\n",
                        career.sessionsPlayed, career.bestSessionStars,
                        sessionFocusLabel(static_cast<SessionGrade::Focus>(career.lastFocus)));
        } else {
            std::printf(
                "[mdojoxr] career: entering session #%u — best grade %u/5 stars, "
                "carry-over focus: %s\n",
                career.sessionsPlayed + 1, career.bestSessionStars,
                sessionFocusLabel(static_cast<SessionGrade::Focus>(career.lastFocus)));
        }
    }

    // Turn that carried verdict into the session's actual training directive
    // (training/TrainingFocus.h). Purely derived from the career profile and
    // printed as an opening cue; the plan's emphasis knobs are the extension
    // point a mode can later scale its adaptive mechanic by. Always printed —
    // a first-ever run opens on the warm-up plan instead of staying silent.
    std::printf("[mdojoxr] %s%s — %s\n", replayRun ? "REVIEW: " : "", focusPlan.title,
                focusPlan.directive.c_str());
}

// The HUD needs a TTF for the text pass. Prefer a project override, then
// the Debian system fonts mGFX's own demos rely on. Returns nullptr (HUD
// disabled) when nothing is found — the game must still run without it.
const char* resolveHudFont() {
    static const char* candidates[] = {
        "assets/fonts/hud.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    };
    for (const char* path : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) return path;
    }
    return nullptr;
}

}  // namespace

DojoApp::DojoApp(AppOptions options) : m_options(std::move(options)) {}

int DojoApp::run() {
    using namespace mgfx;

    // ── Tracking ingress first ────────────────────────────────────────────
    // Replay files are persisted recorder truth. Validate/select that source
    // before creating any window, Vulkan resource, or scene asset: a corrupt
    // or semantically invalid recording is an input failure, not a renderer
    // failure. This keeps the authoritative flow explicit and lets replay
    // rejection fail fast on machines where desktop presentation is unavailable.
    TrackingPipeline trackingPipeline(m_options.enableXR, m_options.basicGame,
                                      m_options.replayPath, m_options.replayOnce);
    if (!m_options.replayPath.empty() && !trackingPipeline.replaying()) {
        std::fprintf(stderr, "[mdojoxr] replay failed, aborting before desktop preview startup\n");
        return 1;
    }

    // ── Bring-up: window, swapchain, engine ─────────────────────────────────
    vk::Context ctx(vk::Context::CreateInfo{
        .width  = 2560,
        .height = 1440,
        .title  = "mDojoXR",
    });
    // Default: MAILBOX if offered, else FIFO (vsync — correct for a desktop
    // preview window). --no-vsync opts into IMMEDIATE for profiling/capture
    // runs, where FIFO's present-wait would mask the true render cost
    // (charter §6: the renderer must be easy to profile). VR pacing will
    // come from the OpenXR compositor later, not from this swapchain.
    vk::Swapchain swap(ctx, vk::Swapchain::CreateInfo{
        .preferMailbox   = true,
        .preferImmediate = m_options.noVsync,
    });
    vk::FrameLoop loop(ctx, swap);

    // Standard tier is the only one that currently survives mGFX HEAD's
    // in-flight clustered-lighting refactor (basic() segfaults in an
    // unguarded pass-setup path; see docu/mgfx-head-issues.md).
    // Fixed exposure: auto-exposure hunts on this scene (bright hall +
    // dark space backdrop) and washes the image out.
    Engine::Config engineCfg{};
    engineCfg.postProcess.autoExposureEnabled = false;
    // Slightly under neutral: the room's textureless default-white materials
    // (space-wallpaper/red-lights lost their textures at export) blow out at
    // 1.0 and flatten the back of the hall.
    engineCfg.postProcess.exposure = 0.85f;

    // Render tier: keep the engine default (standard) unless the operator
    // selects one. Lower tiers trade fidelity for frame budget — the lever
    // the VR 72 Hz target will need. parseQualityTier rejects unknown names;
    // fromTier expands the preset into the per-feature flags the Engine reads.
    if (!m_options.quality.empty()) {
        QualityTier tier{};
        if (parseQualityTier(m_options.quality.c_str(), tier)) {
            engineCfg.quality = RenderQuality::fromTier(tier);
        } else {
            std::fprintf(stderr,
                         "[mdojoxr] unknown --quality=%s (use "
                         "basic|mobile|standard|high|ultra); keeping standard\n",
                         m_options.quality.c_str());
        }
    }

    // HUD text overlay: enabled only when a font is available.
    const char* hudFont = resolveHudFont();
    const bool hudEnabled = hudFont != nullptr;
    if (hudEnabled) {
        engineCfg.text.fontPath        = hudFont;
        engineCfg.text.fontPixelHeight = 40.0f;
    } else {
        engineCfg.text.enabled = false;
        std::fprintf(stderr, "[mdojoxr] no HUD font found — running without HUD\n");
    }
    Engine engine(ctx, swap, loop, engineCfg);

    // ── Scene: assets, placements, meshes, materials (render/DojoScene.h) ──
    // Procedural visual kit from the CLI (--no-glow, --stars=N, --animated-dojo,
    // …). --procedural-room passes an empty room path so DojoScene skips the glb
    // and builds a procedural shell from the envelope instead.
    DojoVisualConfig vis{};
    vis.hexGlow     = m_options.visualGlow;
    vis.ledBars     = m_options.visualLed;
    vis.starfield   = m_options.visualStars;
    vis.starCount   = static_cast<std::uint32_t>(std::max(0, m_options.starCount));
    vis.nebulaCount = m_options.visualNebula
                          ? static_cast<std::uint32_t>(std::max(0, m_options.nebulaCount)) : 0u;
    vis.animated    = m_options.animatedDojo;
    const SceneAssetSelection sceneAssets = selectSceneAssets(m_options);
    DojoScene scene(engine, sceneAssets.roomAssetPath, sceneAssets.saberAssetPath, vis);
    const DojoGameplayDrawResources gameplayDraw = scene.gameplayDraw();
    applyDojoEnvironment(engine);

    // Fixed preview composition is authored in DojoSceneLayout (presentation
    // knowledge stays out of the app loop); --basic-game re-aims per frame.
    const DojoPreviewCamera previewCam = dojoPreviewCamera();
    Camera cam{
        .eye     = previewCam.eye,
        .target  = previewCam.target,
        .fovYRad = previewCam.fovYRad,
    };

    // ── Recording branch of the already-selected tracking truth pipeline ──
    if (m_options.record && !trackingPipeline.beginRecording(m_options.sessionDir)) {
        std::fprintf(stderr,
                     "[mdojoxr] recording unavailable — continuing without session file\n");
    }

    // The plan is read once at the composition root. It supplies presentation
    // context on every run, while only live runs translate it into gameplay
    // tuning; replay remains a faithful, career-neutral reproduction.
    const CareerProfile career = loadCareerProfile(m_options.sessionDir + "/career.json");
    const FocusPlan focusPlan = planTrainingFocus(career);
    const bool replayRun = !m_options.replayPath.empty();
    printStartupBanners(m_options, career, focusPlan, replayRun);
    if (!m_options.replayPath.empty() && trackingPipeline.replaying()) {
        std::printf("[mdojoxr] replaying %zu verified frames%s from %s\n",
                    trackingPipeline.replayFrameCount(),
                    m_options.replayOnce ? " once" : "",
                    m_options.replayPath.c_str());
    }

    // Cross-session adaptive bias: last run's weakest pillar (persisted as
    // career.lastFocus) becomes a per-pillar training emphasis
    // (training/TrainingFocus.h), translated here — the composition root — from
    // the training-layer FocusEmphasis into the gameplay-layer SessionTuning, so
    // gameplay/ stays free of any persistence include. This is the GAMEPLAY half
    // of the vision's cross-session training thread: this session's adaptive
    // placement leans toward the dimension that most needs work. Replay stays
    // career-neutral (deterministic reproduction, matching SessionOutcome's
    // replay-skips-merge contract), so the bias is only seeded on a live run —
    // a neutral default otherwise leaves every mode's authored behaviour intact.
    SessionTuning tuning;
    if (!replayRun) {
        tuning.reachEmphasis      = focusPlan.emphasis.reach;
        tuning.symmetryEmphasis   = focusPlan.emphasis.symmetry;
        tuning.smoothnessEmphasis = focusPlan.emphasis.smoothness;
    }

    // The frame loop drives the abstract GameSystem seam; the factory picks the
    // concrete mode (basic free-play or a MeTaImmOrTaL level) from the options
    // and applies the carried tuning uniformly.
    std::unique_ptr<GameSystem> game = makeGameSystem(m_options, tuning);

    // Audio tells (§3.2): the arena emits spatialised combat cues each frame; a
    // backend-agnostic engine (miniaudio on Debian, null when muted/headless)
    // renders them. The loop stays audio-unaware — it just drains and submits.
    std::unique_ptr<audio::AudioEngine> sound = audio::makeAudioEngine(m_options);
    std::printf("[mdojoxr] audio backend: %s\n", sound->backendName());

    // Live "ever true this session" achievement latch + HUD unlock banner
    // (gameplay/AchievementTracker.h explains why exit-time re-evaluation
    // would silently drop non-monotonic achievements like Flawless).
    AchievementTracker achievements;

    uint32_t lastScore = 0;
    uint32_t lastHitsTaken = 0;
    uint32_t lastCombo = 0;
    uint32_t lastBestCombo = 0;

    // Render-loop profiling truth (charter §6): wall-clock deltas, not
    // simulation time — a replay-driven sim clock must not distort the
    // measurement of how fast the renderer actually runs. Deeper per-phase
    // attribution lives in mGFX behind MGFX_FRAME_TRACE=1.
    FrameStats frameStats;
    double lastWallTime = -1.0;

    const auto t0 = std::chrono::steady_clock::now();
    double lastAppTime = 0.0;
    int frameCount = 0;
    while (!ctx.shouldClose()) {
        ctx.pollEvents();

        if (m_options.basicGame && ctx.hasWindow()) {
            const VkExtent2D aimExtent = swap.extent();
            trackingPipeline.setDesktopInput(readDesktopInput(
                ctx.window().glfw(),
                static_cast<int>(aimExtent.width),
                static_cast<int>(aimExtent.height)));
        }

        const double appTime =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (lastWallTime >= 0.0) {
            frameStats.addFrame(appTime - lastWallTime);
        }
        lastWallTime = appTime;

        // ── 1. Raw Capture: one recorder-truth TrackingFrame from whichever
        // source is active (mock/desktop/replay/XR); TrackingPipeline also
        // gates recording. ────────────────────────────────────────────────
        const TrackingPipeline::CaptureResult capture = trackingPipeline.capture(appTime);
        const TrackingFrame& tracking = capture.frame;

        // ── 2. Rules/Training: fold that frame into gameplay truth (score,
        // health, combo, drones/bolts) through the GameSystem seam — the loop
        // never names a concrete mode. Simulation advances on the tracking
        // source's clock (simTime), so a replay reproduces gameplay exactly;
        // wall-clock is reserved for the profiling stats above. ─────────────
        const double simTime = capture.simulationTimeSeconds;
        const float dt = static_cast<float>(std::max(0.0, simTime - lastAppTime));
        lastAppTime = simTime;
        game->update(simTime, dt, tracking);

        // Live achievement check: the same pure evaluateAchievements() the
        // exit path persists, run against the in-progress summaries so a
        // fresh unlock reaches the HUD this session, not just the sidecar.
        // The loop stamps frames/duration because only it knows them (the
        // same boundary rule writeSessionOutcome applies at exit).
        {
            SessionSummary liveCombat = game->summary();
            liveCombat.frames          = static_cast<uint32_t>(frameCount);
            liveCombat.durationSeconds = simTime;
            MovementSummary liveMovement = game->movementSummary();
            liveMovement.frames          = static_cast<uint32_t>(frameCount);
            liveMovement.durationSeconds = simTime;
            achievements.update(liveCombat, liveMovement, dt);
        }

        // Drain this frame's combat cues, place each in the stereo field around
        // the head, and hand them to the audio engine (a no-op when muted).
        const glm::vec3 listener = posePosition(tracking.headsetPose);
        for (const CombatCue& cue : game->arena().cues()) {
            sound->submit(audio::spatializeCue(cue, listener));
        }

        // One-shot frame capture (--screenshot=N, 1-based): request before
        // the matching runFrame so the readback rides that frame's commands.
        if (m_options.screenshotFrame > 0 && frameCount + 1 == m_options.screenshotFrame) {
            const std::string path = m_options.screenshotPath;
            loop.requestCapture([path](const vk::CaptureResult& shot) {
                const bool bgra = shot.format == VK_FORMAT_B8G8R8A8_SRGB ||
                                  shot.format == VK_FORMAT_B8G8R8A8_UNORM;
                if (writeScreenshotPpm(path, shot.width, shot.height, shot.pixels, bgra)) {
                    std::printf("[mdojoxr] screenshot %ux%u -> %s\n",
                                shot.width, shot.height, path.c_str());
                } else {
                    std::fprintf(stderr, "[mdojoxr] screenshot write failed: %s\n",
                                 path.c_str());
                }
            });
        }

        // hud() is a virtual call that rebuilds a HudModel from this frame's
        // already-updated gameplay state (§6: no repeated work in the hot
        // path) -- computed at most once per frame here and shared by both
        // consumers below (basic-game console deltas, then the HUD draw),
        // instead of each one calling it separately for the same answer.
        const bool needsHud = m_options.basicGame || hudEnabled;
        const HudModel hud = needsHud ? game->hud() : HudModel{};

        if (m_options.basicGame) {
            if (changed(lastScore, hud.score)) {
                std::printf("[mdojoxr] score %u (deflections %u)\n",
                            lastScore, hud.deflections);
            }
            if (changed(lastHitsTaken, hud.hitsTaken)) {
                std::printf("[mdojoxr] ouch! bolts taken: %u\n", lastHitsTaken);
            }
            // `|` (not `||`): both sides must run so a change in either value
            // still updates its own `last`, even when the other short-circuits.
            if (changed(lastCombo, hud.combo) | changed(lastBestCombo, hud.bestCombo)) {
                std::printf("[mdojoxr] flow combo %u (best %u)\n",
                            lastCombo, lastBestCombo);
            }
            // First-person-ish view: camera rides just behind the head,
            // looking over the saber shoulder towards the play space;
            // presentation reads tracking truth, never writes it.
            const glm::vec3 head = posePosition(tracking.headsetPose);
            cam.eye    = head + math::vec3(0.0f, 0.05f, 0.30f);
            cam.target = head + math::vec3(0.20f, -0.30f, -1.5f);
        }

        // ── 3. Presentation/Render: gameplay truth only ever flows outward
        // from here on — the draw lambda reads `*game`/`tracking`, it never
        // writes them back (doc §9's one-way flow: renderer must never
        // become gameplay authority). ───────────────────────────────────────
        engine.runFrame(cam, [&](Drawable& draw) {
            scene.drawEnvironment(draw, static_cast<float>(simTime));
            drawDojoGameplay(draw, gameplayDraw, *game, tracking);

            if (hudEnabled) {
                // Swapchain extent, NOT ctx.framebufferSize(): the HUD is laid
                // out in render-target pixels, and the GLFW size query is a
                // synchronous X11 round-trip that stalls 15-40ms under
                // compositor load (measured; was the p95 frame spike).
                const VkExtent2D fbExtent = swap.extent();
                const float fbW = static_cast<float>(fbExtent.width);
                const float fbH = static_cast<float>(fbExtent.height);
                HudLayout hudLayout = buildDojoHud(hud, fbW, fbH);
                const TrackingHudSource trackingHudSource = replayRun
                    ? TrackingHudSource::Replay
                    : (capture.live ? TrackingHudSource::LiveXR
                                    : (m_options.basicGame ? TrackingHudSource::Desktop
                                                           : TrackingHudSource::Mock));
                appendTrackingStatus(hudLayout, tracking, trackingHudSource, fbW, fbH);
                appendTrainingFocusBanner(hudLayout, focusPlan.title, replayRun,
                                          hud.levelLabel[0] != '\0', fbW);
                if (achievements.bannerVisible()) {
                    appendAchievementBanner(hudLayout, achievements.bannerText(), fbW);
                }
                for (std::size_t i = 0; i < hudLayout.count; ++i) {
                    const HudLine& line = hudLayout.lines[i];
                    draw.drawText(line.text, line.anchorPx, line.pxSize, line.color);
                }
            }
        });

        ++frameCount;
        if (m_options.maxFrames > 0 && frameCount >= m_options.maxFrames) {
            std::printf("[mdojoxr] max-frames %d reached, exiting\n", m_options.maxFrames);
            break;
        }
        if (capture.replayComplete) {
            std::printf("[mdojoxr] replay-once completed after %d frames\n", frameCount);
            break;
        }
        if (game->runComplete()) {
            std::printf("[mdojoxr] run complete (%s) after %d frames\n",
                        game->summary().defeated ? "defeated" : "cleared", frameCount);
            break;
        }
    }

    // ── Shutdown: drain GPU + audio, then persist the session outcome ──────
    engine.waitIdle();
    sound->stop();  // join the audio thread + release the device before teardown

    // Finalization flushes the last chunk, so the recording becomes eligible
    // for per-recording sidecars only after a clean shutdown. A failed stream
    // deliberately falls back to session-directory sidecars instead of making
    // partial bytes look like a complete research artifact.
    const bool recordingOk = trackingPipeline.shutdown();
    const std::string recordingPath = trackingPipeline.completedRecordingPath();
    if (!recordingOk) {
        std::fprintf(stderr,
                     "[mdojoxr] recording failed; session sidecars will not attach to it\n");
    }

    // Session exit — snapshot the end-of-session truth ONCE, then feed every
    // consumer from that single snapshot. Both summaries are pure reads of the
    // system's final state (GameSystem::summary / movementSummary); taking them
    // once here rather than re-deriving per consumer keeps persistence, the
    // career merge, and the on-screen grade reading the *same* numbers, and
    // avoids re-walking the movement analytics at shutdown. One truth, many
    // consumers (charter §9 one-way flow).
    const SessionSummary  combat   = game->summary();
    const MovementSummary movement = game->movementSummary();

    const SessionOutcomeResult outcome = writeSessionOutcome(SessionOutcomeInput{
        .combat          = combat,
        .movement        = movement,
        .achievements    = achievements.unlocked(),
        .recordingPath   = recordingPath,
        .sessionDir      = m_options.sessionDir,
        .frames          = static_cast<uint32_t>(frameCount),
        .durationSeconds = lastAppTime,
        // A replay run aborts early unless the replay source actually
        // engaged (see the replaying() check after pipeline construction),
        // so a non-empty replay path here means this run replayed.
        .replayRun       = !m_options.replayPath.empty(),
    });
    if (outcome.career.newBestCombo) {
        std::printf("[mdojoxr] NEW CAREER-BEST COMBO: %u (session #%u)\n",
                    outcome.career.profile.bestComboEver,
                    outcome.career.profile.sessionsPlayed);
    }
    // Movement-pillar progression: a new career-best grade is the wellness
    // counterpart to the combo line -- the player's best-ever movement session.
    if (outcome.career.newBestGrade) {
        std::printf("[mdojoxr] NEW CAREER-BEST GRADE: %u/5 stars (session #%u)\n",
                    outcome.career.profile.bestSessionStars,
                    outcome.career.profile.sessionsPlayed);
    }
    // Career-first unlocks (replay runs never set these: SessionOutcome's
    // replay guard skips the merge, leaving the mask zero). The mask only
    // ever carries bits achievementBit() produced from valid ids, so every
    // set bit maps back to a labeled AchievementId.
    for (uint32_t bit = 0; bit < 32; ++bit) {
        if (outcome.career.firstUnlockedMask & (1u << bit)) {
            std::printf("[mdojoxr] NEW CAREER ACHIEVEMENT: %s\n",
                        achievementLabel(static_cast<AchievementId>(bit)));
        }
    }

    // Session grade: the three movement-truth pillars (reach coverage, hand
    // symmetry, swing smoothness) synthesised into one actionable verdict plus
    // the weakest dimension to train next (movement/SessionGrade.h). Derived
    // from the SAME `movement` snapshot the sidecar persisted — not re-read —
    // so the live takeaway and report_session.py can never disagree.
    const SessionGrade grade = gradeSession(movement);
    std::printf("[mdojoxr] session grade: %u/5 stars (%.0f%%) — next focus: %s\n",
                grade.stars, grade.score01 * 100.0f, sessionFocusLabel(grade.focus));

    if (frameStats.frames() > 0) {
        std::printf("[mdojoxr] frame stats: %u frames, avg %.2fms, "
                    "p50 %.2fms, p95 %.2fms, p99 %.2fms, max %.2fms\n",
                    frameStats.frames(), frameStats.averageMs(),
                    frameStats.percentileMs(50.0), frameStats.percentileMs(95.0),
                    frameStats.percentileMs(99.0), frameStats.maxMs());
    }

    const HudModel finalHud = game->hud();
    std::printf("[mdojoxr] clean exit after %d frames (%llu live XR-tracked, "
                "score %u, deflections %u, drones destroyed %u, bolts taken %u, "
                "best combo %u, achievements %zu, career sessions %u)\n",
                frameCount,
                static_cast<unsigned long long>(trackingPipeline.liveTrackedFrames()),
                finalHud.score, finalHud.deflections, combat.dronesDestroyed,
                finalHud.hitsTaken, finalHud.bestCombo, achievements.unlocked().count,
                outcome.career.profile.sessionsPlayed);
    if (!outcome.allWritesSucceeded) {
        std::fprintf(stderr,
                     "[mdojoxr] session completed, but one or more persistence writes failed\n");
    }
    return (!recordingOk || sessionOutcomeExitCode(outcome) != 0) ? 1 : 0;
}

}  // namespace mdojo
