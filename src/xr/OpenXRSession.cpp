#include "xr/OpenXRSession.h"

#include <cstdio>

#ifdef MDOJO_HAS_OPENXR

#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#define XR_USE_TIMESPEC 1
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

// Action-set recipe mined from MeTaDoJoXR src/core/SessionManagerInput.cpp,
// reduced to the v1 channel set: hand poses, trigger, grip, thumbstick,
// primary/secondary/menu buttons.

namespace mdojo {

namespace {

constexpr int kLeft  = 0;
constexpr int kRight = 1;

bool xrOk(XrResult r, const char* what) {
    if (XR_SUCCEEDED(r)) return true;
    std::fprintf(stderr, "[mdojoxr::xr] %s failed: %d\n", what, static_cast<int>(r));
    return false;
}

TrackingPose toTrackingPose(const XrPosef& p) {
    TrackingPose out;
    out.position[0] = p.position.x;
    out.position[1] = p.position.y;
    out.position[2] = p.position.z;
    out.orientation[0] = p.orientation.x;
    out.orientation[1] = p.orientation.y;
    out.orientation[2] = p.orientation.z;
    out.orientation[3] = p.orientation.w;
    return out;
}

}  // namespace

struct OpenXRSession::Impl {
    XrInstance instance = XR_NULL_HANDLE;
    XrSystemId systemId = XR_NULL_SYSTEM_ID;
    XrSession  session  = XR_NULL_HANDLE;
    XrSessionState state = XR_SESSION_STATE_UNKNOWN;
    bool sessionBegun = false;

    XrSpace refSpace  = XR_NULL_HANDLE;   // LOCAL
    XrSpace viewSpace = XR_NULL_HANDLE;   // head

    XrActionSet actionSet = XR_NULL_HANDLE;
    XrAction poseAction      = XR_NULL_HANDLE;
    XrAction triggerAction   = XR_NULL_HANDLE;
    XrAction gripAction      = XR_NULL_HANDLE;
    XrAction thumbstickAction= XR_NULL_HANDLE;
    XrAction primaryAction   = XR_NULL_HANDLE;
    XrAction secondaryAction = XR_NULL_HANDLE;
    XrAction menuAction      = XR_NULL_HANDLE;
    XrPath handPath[2]  = {XR_NULL_PATH, XR_NULL_PATH};
    XrSpace handSpace[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE};

    PFN_xrConvertTimespecTimeToTimeKHR convertTimespec = nullptr;

    XrPath path(const char* s) const {
        XrPath p = XR_NULL_PATH;
        xrStringToPath(instance, s, &p);
        return p;
    }
};

OpenXRSession::~OpenXRSession() { shutdown(); }

bool OpenXRSession::initialize() {
    m_impl = new Impl();
    Impl& xr = *m_impl;

    // ── Runtime + extension probe ────────────────────────────────────────
    uint32_t extCount = 0;
    if (!xrOk(xrEnumerateInstanceExtensionProperties(nullptr, 0, &extCount, nullptr),
              "enumerate extensions (no runtime?)")) {
        return false;
    }
    std::vector<XrExtensionProperties> exts(extCount, {XR_TYPE_EXTENSION_PROPERTIES});
    xrEnumerateInstanceExtensionProperties(nullptr, extCount, &extCount, exts.data());

    auto hasExt = [&](const char* name) {
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    if (!hasExt(XR_MND_HEADLESS_EXTENSION_NAME) ||
        !hasExt(XR_KHR_CONVERT_TIMESPEC_TIME_EXTENSION_NAME)) {
        std::fprintf(stderr,
            "[mdojoxr::xr] runtime lacks %s / %s — tracking-only session not possible\n",
            XR_MND_HEADLESS_EXTENSION_NAME, XR_KHR_CONVERT_TIMESPEC_TIME_EXTENSION_NAME);
        return false;
    }

    const char* enabled[] = {
        XR_MND_HEADLESS_EXTENSION_NAME,
        XR_KHR_CONVERT_TIMESPEC_TIME_EXTENSION_NAME,
    };

    XrInstanceCreateInfo ici{XR_TYPE_INSTANCE_CREATE_INFO};
    std::snprintf(ici.applicationInfo.applicationName,
                  sizeof(ici.applicationInfo.applicationName), "mDojoXR");
    ici.applicationInfo.applicationVersion = 1;
    std::snprintf(ici.applicationInfo.engineName,
                  sizeof(ici.applicationInfo.engineName), "mGFX");
    ici.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    ici.enabledExtensionCount = 2;
    ici.enabledExtensionNames = enabled;
    if (!xrOk(xrCreateInstance(&ici, &xr.instance), "xrCreateInstance")) return false;

    xrGetInstanceProcAddr(xr.instance, "xrConvertTimespecTimeToTimeKHR",
                          reinterpret_cast<PFN_xrVoidFunction*>(&xr.convertTimespec));
    if (!xr.convertTimespec) {
        std::fprintf(stderr, "[mdojoxr::xr] missing xrConvertTimespecTimeToTimeKHR\n");
        return false;
    }

    XrSystemGetInfo sgi{XR_TYPE_SYSTEM_GET_INFO};
    sgi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    if (!xrOk(xrGetSystem(xr.instance, &sgi, &xr.systemId), "xrGetSystem")) return false;

    // ── Headless session (no graphics binding) ──────────────────────────
    XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
    sci.systemId = xr.systemId;
    if (!xrOk(xrCreateSession(xr.instance, &sci, &xr.session), "xrCreateSession(headless)")) {
        return false;
    }

    XrReferenceSpaceCreateInfo rci{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rci.poseInReferenceSpace.orientation.w = 1.0f;
    rci.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    if (!xrOk(xrCreateReferenceSpace(xr.session, &rci, &xr.refSpace),
              "create LOCAL space")) return false;
    rci.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
    if (!xrOk(xrCreateReferenceSpace(xr.session, &rci, &xr.viewSpace),
              "create VIEW space")) return false;

    // ── Actions ──────────────────────────────────────────────────────────
    xr.handPath[kLeft]  = xr.path("/user/hand/left");
    xr.handPath[kRight] = xr.path("/user/hand/right");

    XrActionSetCreateInfo asci{XR_TYPE_ACTION_SET_CREATE_INFO};
    std::snprintf(asci.actionSetName, sizeof(asci.actionSetName), "gameplay");
    std::snprintf(asci.localizedActionSetName, sizeof(asci.localizedActionSetName), "Gameplay");
    if (!xrOk(xrCreateActionSet(xr.instance, &asci, &xr.actionSet), "create action set")) {
        return false;
    }

    auto makeAction = [&](const char* name, XrActionType type, XrAction& out) {
        XrActionCreateInfo aci{XR_TYPE_ACTION_CREATE_INFO};
        aci.actionType = type;
        std::snprintf(aci.actionName, sizeof(aci.actionName), "%s", name);
        std::snprintf(aci.localizedActionName, sizeof(aci.localizedActionName), "%s", name);
        aci.countSubactionPaths = 2;
        aci.subactionPaths = xr.handPath;
        return xrOk(xrCreateAction(xr.actionSet, &aci, &out), name);
    };

    if (!makeAction("hand_pose",  XR_ACTION_TYPE_POSE_INPUT,     xr.poseAction))       return false;
    if (!makeAction("trigger",    XR_ACTION_TYPE_FLOAT_INPUT,    xr.triggerAction))    return false;
    if (!makeAction("grip",       XR_ACTION_TYPE_FLOAT_INPUT,    xr.gripAction))       return false;
    if (!makeAction("thumbstick", XR_ACTION_TYPE_VECTOR2F_INPUT, xr.thumbstickAction)) return false;
    if (!makeAction("primary",    XR_ACTION_TYPE_BOOLEAN_INPUT,  xr.primaryAction))    return false;
    if (!makeAction("secondary",  XR_ACTION_TYPE_BOOLEAN_INPUT,  xr.secondaryAction))  return false;
    if (!makeAction("menu",       XR_ACTION_TYPE_BOOLEAN_INPUT,  xr.menuAction))       return false;

    // Oculus Touch (Quest) — full binding set.
    {
        std::vector<XrActionSuggestedBinding> b = {
            {xr.poseAction,       xr.path("/user/hand/left/input/grip/pose")},
            {xr.poseAction,       xr.path("/user/hand/right/input/grip/pose")},
            {xr.triggerAction,    xr.path("/user/hand/left/input/trigger/value")},
            {xr.triggerAction,    xr.path("/user/hand/right/input/trigger/value")},
            {xr.gripAction,       xr.path("/user/hand/left/input/squeeze/value")},
            {xr.gripAction,       xr.path("/user/hand/right/input/squeeze/value")},
            {xr.thumbstickAction, xr.path("/user/hand/left/input/thumbstick")},
            {xr.thumbstickAction, xr.path("/user/hand/right/input/thumbstick")},
            {xr.primaryAction,    xr.path("/user/hand/left/input/x/click")},
            {xr.primaryAction,    xr.path("/user/hand/right/input/a/click")},
            {xr.secondaryAction,  xr.path("/user/hand/left/input/y/click")},
            {xr.secondaryAction,  xr.path("/user/hand/right/input/b/click")},
            {xr.menuAction,       xr.path("/user/hand/left/input/menu/click")},
        };
        XrInteractionProfileSuggestedBinding spb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        spb.interactionProfile = xr.path("/interaction_profiles/oculus/touch_controller");
        spb.suggestedBindings = b.data();
        spb.countSuggestedBindings = static_cast<uint32_t>(b.size());
        xrOk(xrSuggestInteractionProfileBindings(xr.instance, &spb), "suggest touch bindings");
    }
    // Khronos simple controller — pose + select-as-trigger fallback.
    {
        std::vector<XrActionSuggestedBinding> b = {
            {xr.poseAction,    xr.path("/user/hand/left/input/grip/pose")},
            {xr.poseAction,    xr.path("/user/hand/right/input/grip/pose")},
            {xr.triggerAction, xr.path("/user/hand/left/input/select/click")},
            {xr.triggerAction, xr.path("/user/hand/right/input/select/click")},
            {xr.menuAction,    xr.path("/user/hand/left/input/menu/click")},
        };
        XrInteractionProfileSuggestedBinding spb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        spb.interactionProfile = xr.path("/interaction_profiles/khr/simple_controller");
        spb.suggestedBindings = b.data();
        spb.countSuggestedBindings = static_cast<uint32_t>(b.size());
        xrOk(xrSuggestInteractionProfileBindings(xr.instance, &spb), "suggest simple bindings");
    }

    XrSessionActionSetsAttachInfo attach{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
    attach.countActionSets = 1;
    attach.actionSets = &xr.actionSet;
    if (!xrOk(xrAttachSessionActionSets(xr.session, &attach), "attach action sets")) return false;

    for (int hand : {kLeft, kRight}) {
        XrActionSpaceCreateInfo asi{XR_TYPE_ACTION_SPACE_CREATE_INFO};
        asi.action = xr.poseAction;
        asi.subactionPath = xr.handPath[hand];
        asi.poseInActionSpace.orientation.w = 1.0f;
        if (!xrOk(xrCreateActionSpace(xr.session, &asi, &xr.handSpace[hand]),
                  "create hand action space")) return false;
    }

    m_running = true;
    std::printf("[mdojoxr::xr] headless OpenXR session created (tracking-only)\n");
    return true;
}

bool OpenXRSession::sample(XRSample& out) {
    if (!m_running || !m_impl) return false;
    Impl& xr = *m_impl;

    // ── Event pump / session state machine ──────────────────────────────
    XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
    while (xrPollEvent(xr.instance, &ev) == XR_SUCCESS) {
        if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
            const auto& sc = *reinterpret_cast<XrEventDataSessionStateChanged*>(&ev);
            xr.state = sc.state;
            if (sc.state == XR_SESSION_STATE_READY && !xr.sessionBegun) {
                XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                // Ignored for headless sessions, but must be a valid enum.
                bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                if (xrOk(xrBeginSession(xr.session, &bi), "xrBeginSession")) {
                    xr.sessionBegun = true;
                }
            } else if (sc.state == XR_SESSION_STATE_STOPPING) {
                xrEndSession(xr.session);
                xr.sessionBegun = false;
            } else if (sc.state == XR_SESSION_STATE_EXITING ||
                       sc.state == XR_SESSION_STATE_LOSS_PENDING) {
                m_running = false;
            }
        }
        ev = {XR_TYPE_EVENT_DATA_BUFFER};
    }
    if (!xr.sessionBegun) return false;

    // ── Time: host monotonic now → XrTime ────────────────────────────────
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    XrTime now = 0;
    if (!XR_SUCCEEDED(xr.convertTimespec(xr.instance, &ts, &now))) return false;
    out.timeNs = now;

    // ── Input sync ───────────────────────────────────────────────────────
    XrActiveActionSet active{xr.actionSet, XR_NULL_PATH};
    XrActionsSyncInfo sync{XR_TYPE_ACTIONS_SYNC_INFO};
    sync.countActiveActionSets = 1;
    sync.activeActionSets = &active;
    xrSyncActions(xr.session, &sync);  // FOCUSED-only; harmless earlier

    // ── Head pose ────────────────────────────────────────────────────────
    XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
    if (XR_SUCCEEDED(xrLocateSpace(xr.viewSpace, xr.refSpace, now, &loc))) {
        constexpr XrSpaceLocationFlags kValid =
            XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
        out.headTracked = (loc.locationFlags & kValid) == kValid;
        if (out.headTracked) out.head = toTrackingPose(loc.pose);
    }

    // ── Controllers ──────────────────────────────────────────────────────
    for (int hand : {kLeft, kRight}) {
        TrackingPose*    pose    = (hand == kLeft) ? &out.leftPose    : &out.rightPose;
        bool*            tracked = (hand == kLeft) ? &out.leftTracked : &out.rightTracked;
        ControllerState* state   = (hand == kLeft) ? &out.leftState   : &out.rightState;

        XrSpaceLocation hl{XR_TYPE_SPACE_LOCATION};
        if (XR_SUCCEEDED(xrLocateSpace(xr.handSpace[hand], xr.refSpace, now, &hl))) {
            constexpr XrSpaceLocationFlags kValid =
                XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
            *tracked = (hl.locationFlags & kValid) == kValid;
            if (*tracked) *pose = toTrackingPose(hl.pose);
        }

        XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
        gi.subactionPath = xr.handPath[hand];

        XrActionStateFloat f{XR_TYPE_ACTION_STATE_FLOAT};
        gi.action = xr.triggerAction;
        if (XR_SUCCEEDED(xrGetActionStateFloat(xr.session, &gi, &f)) && f.isActive) {
            state->trigger = f.currentState;
        }
        gi.action = xr.gripAction;
        if (XR_SUCCEEDED(xrGetActionStateFloat(xr.session, &gi, &f)) && f.isActive) {
            state->grip = f.currentState;
        }

        XrActionStateVector2f v2{XR_TYPE_ACTION_STATE_VECTOR2F};
        gi.action = xr.thumbstickAction;
        if (XR_SUCCEEDED(xrGetActionStateVector2f(xr.session, &gi, &v2)) && v2.isActive) {
            state->thumbstickX = v2.currentState.x;
            state->thumbstickY = v2.currentState.y;
        }

        state->buttons = 0;
        XrActionStateBoolean bl{XR_TYPE_ACTION_STATE_BOOLEAN};
        gi.action = xr.primaryAction;
        if (XR_SUCCEEDED(xrGetActionStateBoolean(xr.session, &gi, &bl)) && bl.isActive && bl.currentState) {
            state->buttons |= ControllerButton::Primary;
        }
        gi.action = xr.secondaryAction;
        if (XR_SUCCEEDED(xrGetActionStateBoolean(xr.session, &gi, &bl)) && bl.isActive && bl.currentState) {
            state->buttons |= ControllerButton::Secondary;
        }
        gi.action = xr.menuAction;
        if (XR_SUCCEEDED(xrGetActionStateBoolean(xr.session, &gi, &bl)) && bl.isActive && bl.currentState) {
            state->buttons |= ControllerButton::Menu;
        }
    }
    return true;
}

void OpenXRSession::shutdown() {
    if (!m_impl) return;
    Impl& xr = *m_impl;
    for (int hand : {kLeft, kRight}) {
        if (xr.handSpace[hand] != XR_NULL_HANDLE) xrDestroySpace(xr.handSpace[hand]);
    }
    if (xr.actionSet != XR_NULL_HANDLE) xrDestroyActionSet(xr.actionSet);
    if (xr.viewSpace != XR_NULL_HANDLE) xrDestroySpace(xr.viewSpace);
    if (xr.refSpace  != XR_NULL_HANDLE) xrDestroySpace(xr.refSpace);
    if (xr.session   != XR_NULL_HANDLE) xrDestroySession(xr.session);
    if (xr.instance  != XR_NULL_HANDLE) xrDestroyInstance(xr.instance);
    delete m_impl;
    m_impl = nullptr;
    m_running = false;
}

}  // namespace mdojo

#else  // !MDOJO_HAS_OPENXR — desktop-only build

namespace mdojo {

OpenXRSession::~OpenXRSession() = default;

bool OpenXRSession::initialize() {
    std::fprintf(stderr, "[mdojoxr::xr] built without OpenXR — mock tracking only\n");
    return false;
}

bool OpenXRSession::sample(XRSample&) { return false; }

void OpenXRSession::shutdown() { m_running = false; }

}  // namespace mdojo

#endif
