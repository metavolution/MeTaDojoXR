#pragma once

// MovementCoverage — the smallest real instance of the "Snapshot/Derived
// Analytics -> Rules/Training/Haptics" step named in the project vision's
// one-way flow (doc §9: XR/Input -> Raw Capture -> Snapshot/Derived
// Analytics -> Rules/Training/Haptics -> Presentation -> Render ->
// Persistence/Review) but not yet built anywhere in the runtime.
//
// tools/report_session.py already turns a *finished* recording into movement
// prompts (span, asymmetry, reach) after the fact. This is the live
// in-session counterpart the vision's Gameplay Scope (§12) calls a "basic
// movement prompt": it watches the saber hand's reach envelope relative to
// the head, frame by frame, purely from recorder-truth TrackingFrame data,
// and raises a short coaching cue when one whole region of the reach
// envelope (overhead, low guard, wide side-to-side) has gone unused for a
// while — nudging exactly the kind of underused range the vision's Core
// Goals call out, without waiting for a post-session report.
//
// Deterministic and driven purely by dt (never wall clock), so a tracking
// replay reproduces the same prompts. Read-only over TrackingFrame; owns no
// gameplay/scoring truth, mirroring how CombatArena's cues stay backend-free
// and presentation-only. A game system holds one instance, calls update()
// once per frame, and reads activePrompt() into its HudModel — the render
// bridge never has to know how the prompt was derived.
//
// summary() closes the loop the vision's Core Goals describe end-to-end
// ("...presentation and feedback -> session report, replay, and progression
// persistence"): combat truth already survives a run via SessionSummary /
// CombatSummaryWriter; movement coaching did not survive past the HUD until
// this — summary() is the same idea (a tiny, POD, end-of-run aggregate) so
// the owning system and persistence layer can treat it identically.

#include <cmath>
#include <cstdint>

#include "gameplay/Saber.h"
#include "movement/FlowQuality.h"
#include "movement/HandStep.h"
#include "movement/ReachCoverage.h"
#include "tracking/BodyPosture.h"
#include "tracking/TrackingFrame.h"

namespace mdojo {

enum class MovementPromptId : uint8_t {
    None,
    ReachOverhead,   // hand has stayed at/below head height for a while
    ReachLow,        // hand has stayed high (no low guard) for a while
    ReachSideways,   // hand has stayed close to the body's centreline
    OffHandPassive,  // left hand is tracked but has stayed low/idle for a while
    JerkyMotion,     // measured swing smoothness has stayed low for a while
};

// End-of-run movement-coaching outcome — the movement-pillar counterpart to
// GameSystem's SessionSummary. `frames`/`durationSeconds` are filled by the
// app loop (mirroring SessionSummary); the prompt counts and active time are
// filled by MovementCoverage::summary(). Persisted as JSON beside the combat
// summary so a session's coaching history survives into report/review
// without re-simulating.
struct MovementSummary {
    uint32_t frames             = 0;     // filled by the app loop
    double   durationSeconds    = 0.0;   // filled by the app loop
    uint32_t overheadPrompts    = 0;     // times an overhead nudge triggered
    uint32_t lowGuardPrompts    = 0;     // times a low-guard nudge triggered
    uint32_t sidewaysPrompts    = 0;     // times a wide-swing nudge triggered
    uint32_t offHandPrompts     = 0;     // times an off-hand-passive nudge triggered
    float    promptActiveSeconds = 0.0f; // total time any nudge was on screen
    // Per-hand cumulative path length (metres) and their imbalance -- the
    // vision's "asymmetries" pillar measured directly, not inferred from
    // prompt counts. travelAsymmetryIndex is |R-L|/(R+L) in [0,1]: 0 = both
    // hands travel equally, 1 = one hand does all the moving. It stays 0
    // until BOTH hands have been tracked at least once AND the combined
    // travel is meaningful (kMinTravelForAsymmetryM) -- a hand the runtime
    // never saw is a tracking gap, not an imbalance.
    float    rightHandTravelM     = 0.0f;
    float    leftHandTravelM      = 0.0f;
    float    travelAsymmetryIndex = 0.0f;
    // Spatial reach outcome (ReachCoverage, same directory) -- the vision's
    // "underused ranges of motion" pillar persisted, not just hinted at
    // live: how much of the 20-cell front training envelope the saber hand
    // actually visited (0..1), and how many cells stayed dead. Additive v1
    // fields, same pattern as the travel trio above -- every reader uses
    // absent-tolerant access, so old sidecars stay valid.
    float    reachEnvelopeCoverage01 = 0.0f;
    uint32_t reachDeadCellCount      = 0;
    // Motion-quality outcome (FlowQuality, same directory) -- the wellness
    // pillar's HOW to the reach fields' WHERE: time-averaged swing
    // smoothness (1 = flowing arcs, 0 = jitter/corrections), how much
    // moving time backed that verdict (readers gate on
    // FlowQuality::kMinVerdictSeconds), deliberate stillness, and the
    // session's fastest swing. Additive v1 fields, same contract as above.
    float    flowSmoothness01   = 0.0f;
    float    flowSampleSeconds  = 0.0f;
    float    stillnessSeconds   = 0.0f;
    float    peakHandSpeedMps   = 0.0f;
    // Times the live jerky-swings nudge started (the motion-quality
    // counterpart to the four region prompt counts above). Additive v1
    // field, same absent-tolerant reader contract.
    uint32_t jerkyPrompts       = 0;
};

// Short, presentation-facing coaching line for a prompt id. Empty for None so
// callers can drop it straight into a HudModel::movementPrompt buffer.
inline const char* movementPromptText(MovementPromptId id) {
    switch (id) {
        case MovementPromptId::ReachOverhead:  return "TRY: SWING OVERHEAD";
        case MovementPromptId::ReachLow:       return "TRY: A LOW GUARD";
        case MovementPromptId::ReachSideways:  return "TRY: WIDER SIDE SWINGS";
        case MovementPromptId::OffHandPassive: return "TRY: RAISE YOUR OFF-HAND GUARD";
        case MovementPromptId::JerkyMotion:    return "TRY: SLOW, SMOOTH ARCS";
        case MovementPromptId::None:           return "";
    }
    return "";
}

class MovementCoverage {
public:
    // Silence before a region is considered "unused" and worth a nudge.
    static constexpr float kIdleSeconds = 8.0f;
    // Hand at/above (head - band) counts as an overhead reach.
    static constexpr float kOverheadBandM = 0.15f;
    // Hand at/below (head - band) counts as a low guard.
    static constexpr float kLowBandM = 0.35f;
    // Hand at/beyond this lateral offset from the head counts as "wide".
    static constexpr float kWideLateralM = 0.30f;
    // Off-hand counts as "raised" (engaged) once it clears this far below
    // head height — a modest lift off a passive, hip-level rest, not a full
    // overhead reach (the off-hand's job here is guard/balance, not a swing).
    // Compatibility alias for existing analytics/report contracts. The
    // posture meaning itself is owned at the tracking boundary so rules and
    // desktop synthesis cannot silently drift from this threshold.
    static constexpr float kOffHandRaiseBandM = BodyPosture::kOffHandGuardRaiseBandM;
    // How long the off-hand nudge stays won past the idle threshold before
    // stepping aside. Unlike the three reach regions above — whose "since"
    // timers get reset by the player's own motion sweeping back through
    // them — nothing here can reset the off-hand timer while it truly never
    // moves (true today of every desktop/mock tracking source: the left
    // hand sits at a *constant* offset from the head, by construction, since
    // no gameplay yet drives it). Without a cap the off-hand nudge would win
    // the shared HUD slot once and then never let go for the rest of the
    // session, permanently starving the other three prompts. Capping and
    // self-resetting keeps it "nudge, then rearm for another idle window" —
    // the same one-shot-per-idle-window shape the others get for free.
    static constexpr float kOffHandDisplaySeconds = 4.0f;
    // Cap on how many times the off-hand nudge is allowed to *start* in one
    // session. Rearming (above) stops the nudge from camping the HUD slot
    // forever, but on a tracking source that never moves the off hand at all
    // (true today of every desktop/mock source), rearming alone still means
    // the same unactionable nudge repeats roughly every idle+display window
    // for the entire session. Once it has started this many times, treat the
    // signal as "made its point" and stop selecting it — permanently freeing
    // the shared HUD slot for the other three (still-live) reach prompts.
    // The underlying timer keeps running (not reset here) so the summary's
    // occurrence count and any future off-hand gameplay still see accurate
    // engagement data; only HUD selection is capped.
    static constexpr uint32_t kOffHandMaxOccurrencesPerSession = 3;
    // Live mirror of tools/report_session.py's
    // FLOW_SMOOTHNESS_PROMPT_THRESHOLD: a session-average swing smoothness
    // below this — once FlowQuality's verdict gate (kMinVerdictSeconds of
    // sampled motion) is met — is worth coaching during play, not only in
    // the post-hoc report. Keep the two values in lockstep.
    static constexpr float kJerkySmoothnessThreshold = 0.4f;
    // Same nudge/step-aside/rearm shape as the off-hand pair above, for the
    // same reason: the smoothness average moves slowly, so once it drops
    // below the threshold it can stay there for the whole session — without
    // a display window and a session occurrence cap this nudge would camp
    // the shared HUD slot exactly like a structurally never-moving off hand.
    static constexpr float kJerkyDisplaySeconds = 4.0f;
    static constexpr uint32_t kJerkyMaxOccurrencesPerSession = 3;
    // Teleport boundary for travel accounting — one shared value, owned by
    // the step tracker every motion-truth consumer rides (movement/HandStep.h).
    static constexpr float kMaxHandStepM = HandStepTracker::kMaxStepM;
    // Combined travel below this is a mostly-static session; an asymmetry
    // verdict over centimetres of jitter would be noise, so the index stays 0.
    static constexpr float kMinTravelForAsymmetryM = 2.0f;

    // Advance one frame from recorder truth. Tracking loss pauses (does not
    // penalise) coverage — an untracked hand should not itself count as an
    // unused region. This applies per hand: the right-hand reach envelope
    // (below) needs head + right tracked; the off-hand engagement check
    // (further below) additionally needs the left controller tracked, and
    // simply pauses on its own when that hand isn't visible yet.
    void update(float dt, const TrackingFrame& frame) {
        // Travel bookkeeping runs before the reach-envelope gate below: each
        // hand's path length only needs that hand tracked, and pausing it on
        // an unrelated headset dropout would silently under-report motion.
        accumulateHandTravel(frame);
        // Spatial reach + motion-quality analytics advance on the same
        // (dt, frame) stream. Both gate and clamp for themselves, so feeding
        // them before this class's own tracking gate changes nothing.
        m_reach.update(dt, frame);
        m_flow.update(dt, frame);

        const MovementPromptId previous = m_activePrompt;
        m_activePrompt = MovementPromptId::None;

        if (!frame.headsetTracked || !frame.rightControllerTracked) {
            m_sinceOverhead = 0.0f;
            m_sinceLow      = 0.0f;
            m_sinceWide     = 0.0f;
            m_sinceOffHandActive = 0.0f;
            m_sinceSmoothMotion  = 0.0f;
            return;
        }

        const glm::vec3 head = posePosition(frame.headsetPose);
        const glm::vec3 hand = posePosition(frame.rightControllerPose);
        const float dy = hand.y - head.y;               // + above head
        const float dx = std::fabs(hand.x - head.x);     // lateral offset

        const bool wentOverhead = dy >= -kOverheadBandM;
        const bool wentLow      = dy <= -kLowBandM;
        const bool wentWide     = dx >= kWideLateralM;

        m_sinceOverhead = wentOverhead ? 0.0f : m_sinceOverhead + dt;
        m_sinceLow      = wentLow      ? 0.0f : m_sinceLow + dt;
        m_sinceWide     = wentWide     ? 0.0f : m_sinceWide + dt;

        // Off-hand engagement: a second, independent analytics signal over
        // the *left* controller — "underused ranges of motion" and
        // "asymmetries" from the vision's Core Goals, viewed from the other
        // hand instead of the saber hand's reach envelope. Paused (never
        // counted as passive) while the left controller isn't tracked, so a
        // build/session that never tracks the off-hand at all simply never
        // nudges — it does not get penalised for a signal it can't see.
        if (frame.leftControllerTracked) {
            const bool offHandRaised = BodyPosture::offHandGuardRaised(frame);
            m_sinceOffHandActive = offHandRaised ? 0.0f : m_sinceOffHandActive + dt;
            // Rearm rather than let a hand that structurally never moves
            // camp on the HUD slot forever (see kOffHandDisplaySeconds).
            if (m_sinceOffHandActive >= kIdleSeconds + kOffHandDisplaySeconds) {
                m_sinceOffHandActive = 0.0f;
            }
        } else {
            m_sinceOffHandActive = 0.0f;
        }

        // Motion-quality feeder: unlike the reach timers above (which starve
        // while a *place* goes unvisited), this one accrues while the
        // measured swing quality itself is bad — FlowQuality's session
        // average, past its honesty gate, sitting under the same threshold
        // the report tool coaches on after the fact. Resets the moment the
        // average recovers, on tracking loss (above), and after one
        // idle+display window (the off-hand rearm shape).
        if (m_flow.flowSampleSeconds() >= FlowQuality::kMinVerdictSeconds &&
            m_flow.smoothness01() < kJerkySmoothnessThreshold) {
            m_sinceSmoothMotion += dt;
            if (m_sinceSmoothMotion >= kIdleSeconds + kJerkyDisplaySeconds) {
                m_sinceSmoothMotion = 0.0f;
            }
        } else {
            m_sinceSmoothMotion = 0.0f;
        }

        // At most one line in the HUD: whichever region has been unused
        // longest (and past the idle threshold) wins the shared slot.
        float worst = kIdleSeconds;
        if (m_sinceOverhead > worst) {
            worst = m_sinceOverhead;
            m_activePrompt = MovementPromptId::ReachOverhead;
        }
        if (m_sinceLow > worst) {
            worst = m_sinceLow;
            m_activePrompt = MovementPromptId::ReachLow;
        }
        if (m_sinceWide > worst) {
            worst = m_sinceWide;
            m_activePrompt = MovementPromptId::ReachSideways;
        }
        if (m_sinceOffHandActive > worst &&
            m_offHandOccurrences < kOffHandMaxOccurrencesPerSession) {
            worst = m_sinceOffHandActive;
            m_activePrompt = MovementPromptId::OffHandPassive;
        }
        if (m_sinceSmoothMotion > worst &&
            m_jerkyOccurrences < kJerkyMaxOccurrencesPerSession) {
            worst = m_sinceSmoothMotion;
            m_activePrompt = MovementPromptId::JerkyMotion;
        }

        // Truth-capture bookkeeping for summary(): count a fresh occurrence
        // each time a prompt *starts* (edge-triggered, so one long nudge
        // counts once, not once per frame), and accumulate the total time
        // any nudge was visible.
        if (m_activePrompt != MovementPromptId::None) {
            m_promptActiveSeconds += dt;
            if (m_activePrompt != previous) {
                switch (m_activePrompt) {
                    case MovementPromptId::ReachOverhead:  ++m_overheadOccurrences; break;
                    case MovementPromptId::ReachLow:       ++m_lowOccurrences;      break;
                    case MovementPromptId::ReachSideways:  ++m_wideOccurrences;     break;
                    case MovementPromptId::OffHandPassive: ++m_offHandOccurrences;  break;
                    case MovementPromptId::JerkyMotion:    ++m_jerkyOccurrences;    break;
                    case MovementPromptId::None:            break;
                }
            }
        }
    }

    MovementPromptId activePrompt() const { return m_activePrompt; }

    // Live spatial reach analytics (read-only). Owned here -- beside the
    // region/travel analytics over the same recorder truth -- so the
    // analytics layer owns analytics; a game mode reads focusHint() through
    // this accessor and applies its own placement policy (rules decide).
    const ReachCoverage& reach() const { return m_reach; }
    // Live motion-quality analytics (read-only) -- the extension point for a
    // wellness mode to pace itself on measured flow (FlowGuideMode is the
    // intended consumer); same suggests/decides split as reach().
    const FlowQuality& flow() const { return m_flow; }

    // End-of-run aggregate (frames/durationSeconds left for the caller to
    // fill, matching GameSystem::summary()'s convention).
    MovementSummary summary() const {
        MovementSummary s;
        s.overheadPrompts     = m_overheadOccurrences;
        s.lowGuardPrompts     = m_lowOccurrences;
        s.sidewaysPrompts     = m_wideOccurrences;
        s.offHandPrompts      = m_offHandOccurrences;
        s.promptActiveSeconds = m_promptActiveSeconds;
        s.rightHandTravelM    = m_rightTravelM;
        s.leftHandTravelM     = m_leftTravelM;
        const float total = m_rightTravelM + m_leftTravelM;
        if (m_rightEverTracked && m_leftEverTracked && total >= kMinTravelForAsymmetryM) {
            s.travelAsymmetryIndex = std::fabs(m_rightTravelM - m_leftTravelM) / total;
        }
        s.reachEnvelopeCoverage01 = m_reach.envelopeCoverage01();
        s.reachDeadCellCount      = static_cast<uint32_t>(m_reach.envelopeDeadCellCount());
        // Smoothness is only a verdict with enough sampled motion behind it
        // (FlowQuality's honesty contract); the sample time is persisted so
        // every reader can apply the same gate instead of trusting a 0.
        s.flowSampleSeconds = m_flow.flowSampleSeconds();
        s.flowSmoothness01  = s.flowSampleSeconds >= FlowQuality::kMinVerdictSeconds
                                  ? m_flow.smoothness01() : 0.0f;
        s.stillnessSeconds  = m_flow.stillSeconds();
        s.peakHandSpeedMps  = m_flow.peakSpeedMps();
        s.jerkyPrompts      = m_jerkyOccurrences;
        return s;
    }

private:
    // Fold one frame into the per-hand path lengths. The anchor/dropout/
    // teleport guards live in HandStepTracker (see its header for why all
    // three are required); this layer only decides what a valid step MEANS —
    // here, plain path length per hand.
    void accumulateHandTravel(const TrackingFrame& frame) {
        if (frame.rightControllerTracked) m_rightEverTracked = true;
        if (frame.leftControllerTracked)  m_leftEverTracked  = true;

        glm::vec3 step{0.0f};
        if (m_rightSteps.step(frame.rightControllerTracked,
                              posePosition(frame.rightControllerPose), step)) {
            m_rightTravelM += glm::length(step);
        }
        if (m_leftSteps.step(frame.leftControllerTracked,
                             posePosition(frame.leftControllerPose), step)) {
            m_leftTravelM += glm::length(step);
        }
    }

    ReachCoverage m_reach;
    FlowQuality   m_flow;

    float m_sinceOverhead = 0.0f;
    float m_sinceLow      = 0.0f;
    float m_sinceWide     = 0.0f;
    float m_sinceOffHandActive = 0.0f;
    float m_sinceSmoothMotion  = 0.0f;
    MovementPromptId m_activePrompt = MovementPromptId::None;

    uint32_t m_overheadOccurrences = 0;
    uint32_t m_lowOccurrences      = 0;
    uint32_t m_wideOccurrences     = 0;
    uint32_t m_offHandOccurrences  = 0;
    uint32_t m_jerkyOccurrences    = 0;
    float    m_promptActiveSeconds = 0.0f;

    HandStepTracker m_rightSteps;
    HandStepTracker m_leftSteps;
    bool  m_rightEverTracked = false;
    bool  m_leftEverTracked  = false;
    float m_rightTravelM     = 0.0f;
    float m_leftTravelM      = 0.0f;
};

}  // namespace mdojo
