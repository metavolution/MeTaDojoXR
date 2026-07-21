#include "mgfx/MaterialLibrary.h"
// mgfx/Engine.h — high-level façade tying every subsystem together.
//
// ─── MENTAL MODEL ──────────────────────────────────────────────────────────
// `Engine` is the "I just want to draw some PBR" entry point. It owns:
//
//   * Context  + Swapchain + FrameLoop          (window + Vulkan plumbing)
//   * the canonical set-0 layout                 (atmosphere/lights/view)
//   * the canonical set-1 layout                 (material UBO + albedo)
//   * a pool sized for `maxMaterials` + frames
//   * the mesh pipeline                          (mesh.vert/frag.spv)
//   * per-frame view UBOs + descriptor sets      (already wired)
//   * shared atmosphere + lights UBOs            (re-uploadable each frame)
//
// What the application supplies:
//
//   1. `setAtmosphere(...)` once or per-frame
//   2. `setLights(...)`     once or per-frame
//   3. `createMaterial(Material, optional Image)` → opaque MaterialHandle
//   4. A `runFrame(camera, drawCallback)` per frame
//
// The draw callback receives a `Drawable&` whose only verb is:
//
//      drawable.draw(mesh, material, modelMatrix);
//
// Lower layers (Context, FrameLoop, Mesh, Pipeline, Image, Buffer) stay
// reachable via `engine.context()`, `engine.frameLoop()`, etc. — Engine
// is **strictly optional**. Demos that need finer control (multi-pass,
// custom shaders) skip Engine and use the raw API; demos that just want
// "make a thing render" use Engine.
//
// References:
//   demo/cube/main.cpp + demo/spheres/main.cpp — the exact boilerplate
//   this façade collapses
// ───────────────────────────────────────────────────────────────────────────
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>
#include <unordered_map>
#include <cstring>

#include <string_view>

#include "mgfx/RenderQuality.h"
#include "mgfx/PostProcessConfig.h"
#include "mgfx/ShadowPassConfig.h"
#include "mgfx/TextPassConfig.h"
#include "mgfx/math/Types.h"
#include "mgfx/pbr/Atmosphere.h"
#include "mgfx/pbr/IBLBakeDriver.h"
#include "mgfx/pbr/IBLBakeScheduler.h"
#include "mgfx/pbr/Light.h"
#include "mgfx/pbr/Material.h"
#include "mgfx/pbr/Weather.h"
#include "mgfx/pbr/CameraSnapshot.h"

#include "mgfx/pbr/Tonemap.h"
#include "mgfx/scene/Scene.h"
#include "mgfx/scene/SceneHandle.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/pbr/RenderSchema.h"
#include "mgfx/vk/Context.h"
#include "mgfx/core/TaskGraph.h"
#include "mgfx/vk/AsyncUploader.h"
#include "mgfx/vk/Image.h"
#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/Descriptor.h"
#include "mgfx/vk/XRSwapchain.h"
#include "mgfx/vk/Font.h"
#include "mgfx/vk/FrameLoop.h"
#include "mgfx/vk/Instance.h"
#include "mgfx/vk/Mesh.h"
#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/Swapchain.h"
#include "mgfx/IRenderPass.h"
#include "mgfx/Camera.h"
#include "mgfx/Drawable.h"

namespace mgfx {

class DrawQueue;
class MaterialLibrary;
class ScenePass;
class TextPass;
class FrameOrchestrator;
class ShadowPass;
class PostProcessPipeline;
class MaterialLibrary;
class MeshPass;
class PostProcessPass;
class ScenePass;
class ShadowPass;

class Engine;
class BloomPass;
class DrawQueue;
class HDRPass;
class IBLPass;
class MaterialLibrary;
class MeshPass;
class PostProcessPass;
class ScenePass;
class ShadowPass;
class TextPass;
class FrameOrchestrator;
class ViewOrchestrator;
struct BloomPassConfig;
struct ShadowPassConfig;

namespace vk { class RenderGraph; }

class Engine {
public:
    friend class ViewOrchestrator;
public:
    friend class PostProcessPipeline;
    friend class FrameOrchestrator;
    class ViewOrchestrator* viewOrchestrator() const { return m_viewOrchestrator.get(); }
    
    // Core render loop
    void render(const scene::Scene& scene, const RenderQuality& quality = RenderQuality::standard());

    struct Config {
        // ─── Render quality / feature toggles (AAA-style) ─────────────────
        // Single source of truth for which advanced render features are
        // active. Defaults to `RenderQuality::standard()` — current mGFX
        // behaviour. Pick `::basic()` for the smallest baseline pipeline,
        // or set individual flags to opt features in/out without snapping
        // to a tier. CLI-driven via `quality.parseFromArgv(argc,argv)` in
        // your main(); see `include/mgfx/RenderQuality.h` for the grammar.
        //
        // The flat per-feature fields below (bloomEnabled, shadowMapSize,
        // shadowAtlasSize, …) remain for backwards compatibility; when
        // `quality` is anything other than the default `Standard`, the
        // engine resolves precedence at construction so `quality.*` wins.
        RenderQuality quality{};

        // Default to QHD (2560×1440). The mid-2020s desktop floor is
        // ≥1440p; rendering at 720p makes a Vulkan PBR demo look soft on
        // any modern monitor and obscures details at higher tiers (sharp
        // bloom kernels, AO falloff, FXAA edge response). Demos that need
        // a smaller window can still override these fields explicitly.
        int           windowWidth  = 2560;
        int           windowHeight = 1440;
        const char*   windowTitle  = "mGFX";

        // Optional platform-hosted Vulkan surface. Leave `surfaceFactory`
        // empty for the default GLFW desktop window. Android/native hosts
        // can provide the required instance extensions, a VkSurfaceKHR
        // factory, and framebuffer/event callbacks while keeping the rest
        // of Engine's render flow unchanged.
        std::vector<const char*> instanceExtensions;
        std::function<VkSurfaceKHR(VkInstance)> surfaceFactory;
        std::function<std::pair<int, int>()> framebufferSizeProvider;
        std::function<bool()> shouldCloseCallback;
        std::function<void()> pollEventsCallback;
        std::function<void()> waitEventsCallback;
        std::function<bool()> consumeResizedCallback;

        std::uint32_t framesInFlight = 2;
        std::uint32_t maxMaterials   = 64;
        // Cap on instance entries written by `Drawable::drawInstanced` per
        // frame across all calls. 4096 × 96 B = 384 KB, comfortably small.
        // Bump if a demo throws "instance arena full".
        std::uint32_t maxInstancesPerFrame = 4096;
        VkClearColorValue clearColor = { { 0.06f, 0.07f, 0.09f, 1.0f } };

        // ─── Shadow pass (Phase 2.0) ──────────────────────────────────────
        // Shadow map size (square, D32_SFLOAT). 2048 is a sensible default
        // — sharp enough for the demos, ~16 MB per frame slot.
        ShadowPassConfig shadow;

        // ─── HDR + tonemap post-pass (Phase 2.1) ──────────────────────────
        // Engine renders the scene into an RGBA16F offscreen target, then
        // a full-screen post-pass tonemaps it to the sRGB swapchain.
        //   `tonemapCurve` picks the curve in shaders/post.frag (host
        //   parity in mgfx::pbr::Tonemap).
        //   `exposure` is a linear pre-multiply applied before the curve.
        // Set `tonemapCurve = TonemapCurve::Linear` for a passthrough
        // (clamped) post-pass; the HDR target stays in the path either way.
        PostProcessConfig postProcess;

        // `maxTextGlyphsPerFrame` caps how many glyphs the per-frame text
        // arena can hold; 4096 × 96 B = 384 KB.
        TextPassConfig text;

        // If true, run the shader-contract validator at construction.
        // Off by default; demos that bake the shader source dir at compile
        // time can flip it on. Throws if the contract fails.
        bool validateShaderContract        = false;
        const char* shaderSourceDir         = nullptr;
    };

    explicit Engine(vk::Context& ctx, vk::Swapchain& swap, vk::FrameLoop& loop, const Config& cfg);
    ~Engine();
    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] Config& config() noexcept { return m_cfg; }
    [[nodiscard]] const Config& config() const noexcept { return m_cfg; }

    // Atmosphere + lights are HostVisible-mapped UBOs — calling these is
    // cheap; you can do it every frame for animated environments.
    void setAtmosphere(const pbr::Atmosphere& a);
    void setWeather(const pbr::Weather& w);
    void setLights(const pbr::LightSourceRegistry& reg);

    // Reach-through for material manipulation (Phase 2 refactor)
    MaterialLibrary* materials() { return m_materialLibrary.get(); }



    // ─── Asset adoption (Phase 4 — asset pipeline bridge) ─────────────────
    // Transactional upload of a CPU-side `scene::Scene` (produced by any
    // `IAssetFormatLoader`: glTF/GLB, USD/USDZ, …) into engine GPU resources.
    // Returns an owning `SceneHandle` whose `objects` vector the caller
    // iterates inside their `runFrame` callback to issue draws.
    //
    // The handle is the only thing that owns the new vk::Image / vk::Mesh
    // instances; destroying it releases the GPU memory. The engine's
    // internal material slab is unaffected by destruction (material slots
    // live until engine destruction, by design).
    //
    // Lights and atmosphere from the scene are *not* auto-applied — they
    // are propagated to the handle's `lights` / `atmosphere` fields so the
    // caller can decide whether to merge into an existing
    // `LightSourceRegistry` or replace it. See `SceneHandle.h` for the
    // canonical replay pattern.
    //
    // Idempotent: calling `adopt` twice on the same scene produces two
    // separate (but identical) render handles (useful for spawning multiple
    // instanced draw groups, though EXT_mesh_gpu_instancing handles most
    // needs). Wait for idle before adoption (or use the Metadojo XR
    // async pipeline kick a load → adopt without blocking the caller).
    scene::SceneHandle adopt(const scene::Scene& s);

    // Skinning (Phase 7): update a scene's joint matrices dynamically.
    void updateSkinning(const scene::SceneHandle& h, const std::vector<math::mat4>& joints);

    // Reach-throughs for callers that need to drop below the façade.
    vk::Context&   context()    { return *m_ctx; }
    vk::Swapchain& swapchain()  { return *m_swap; }
    vk::FrameLoop& frameLoop()  { return *m_loop; }
    core::TaskGraph& taskGraph() { return *m_taskGraph; }
    vk::AsyncUploader& asyncUploader() { return *m_asyncUploader; }
    vk::Buffer* jointBuffer(std::uint32_t frameIndex) const { return m_jointBuffers[frameIndex].get(); }
    vk::Image* blackStubHDR() const { return m_blackStubHDR.get(); }

    void enqueueAcquire(std::shared_ptr<vk::Image> image);
    std::vector<std::shared_ptr<vk::Image>> takePendingAcquires();

    struct BufferAcquire { VkBuffer buffer; std::size_t size; };
    void enqueueAcquireBuffer(VkBuffer buffer, std::size_t size);
    std::vector<BufferAcquire> takePendingBufferAcquires();



    // ─── World → screen projection ────────────────────────────────────────
    // Project a world-space point through the current frame's view ·
    // projection (cached at the top of `runFrame`) to screen-pixel
    // coordinates. Origin is top-left, +X right, +Y down — same convention
    // as `Drawable::drawText`. Returns `std::nullopt` when the point is
    // behind the camera (clip.w ≤ 0) so callers can skip drawing.
    //
    // Intended use: per-cell labels in demos that want to track a 3D anchor
    // with screen-space text. Cheaper than adding a real world-space text
    // pipeline; "billboarded" comes for free because 2D text always faces
    // the screen. Call from inside the `runFrame` lambda — the cached
    // matrix is set just before that lambda fires.
    //
    // Returns `std::nullopt` until at least one frame has been recorded
    // (no cached matrix yet). NDC values outside [-1, 1] are returned as
    // off-screen pixel coords; callers can clip per-text or just let the
    // text renderer trim glyphs that fall outside the framebuffer.
    std::optional<math::vec2> projectToScreen(const math::vec3& worldPos) const noexcept;


    // ─── Text overlay font (Phase 3.3) ────────────────────────────────────
    // Bakes `ttfBytes` (or a TTF file at `path`) into the glyph atlas used
    // by `Drawable::drawText`. Calling these flushes pending GPU work
    // (vkDeviceWaitIdle) and replaces the atlas — cheap to call once at
    // startup, expensive to call every frame. After replacement the new
    // atlas is bound to every per-frame text descriptor set automatically.
    void setFont(std::span<const std::byte> ttfBytes,
                 float pixelHeight = 32.0f,
                 std::uint32_t atlasSize = 512);
    void setFontFromFile(const char* path,
                          float pixelHeight = 32.0f,
                          std::uint32_t atlasSize = 512);
    bool  hasFont()         const noexcept;
    float textLineHeight()  const noexcept;
    float textAscent()      const noexcept;
    float textWidth(std::string_view s) const noexcept;

    // Run one frame. The camera drives the view UBO; the callback issues
    // draws via `Drawable`. The callback runs *inside* the dynamic-render
    // begin/end pair — caller doesn't touch attachments or barriers.
    void runFrame(const Camera& cam,
                   const std::function<void(Drawable&)>& cb);

    // Block until the GPU is idle. Call before destroying engine in tests.
    void waitIdle();

private:
    friend class Drawable;
    friend class MeshPass;
    friend class ScenePass;




    // Per-frame pass gates computed once after Drawable collection. This is
    // intentionally small: it keeps runFrame's execution path explicit without
    // turning the Engine into a general render graph.
    struct FrameRenderPlan {
        bool writeNormalGBuffer             = false;
        bool postNeedsDepth                 = false;
        bool refractionEnabled              = false;
        bool hasTranslucent                 = false;
        bool translucentPipelinesAvailable = false;
        bool shadowPipelinesAvailable       = false;
    };



    void updateSnapshots(const vk::FrameContext& fc);
    void checkRenderTargets();
    // Phase 4: Modular per-eye render graph construction
    // EDUCATIONAL: Extracting the pass configuration into a dedicated method
    // makes the main frame orchestrator cleaner and simplifies multi-view rendering.
    FrameRenderPlan buildFrameRenderPlan(const std::vector<Drawable::Item>& items) const;

    void initLayoutsAndPipeline();
    void initWhiteAlbedo();
    void initBlackStubHDR();         // Phase 3.7+ — 1×1 RGBA16F black fallback

    // Phase 4.opt — material stubs for the five live per-material texture
    // samplers: albedo, normal, MRAO, emissive, and occlusion. Bindings
    // 6-11 in RenderSchema.h are reserved future KHR texture slots, not
    // part of this Engine layout yet. Each live stub is 1×1 so the
    // descriptor write costs nothing yet keeps the shader sampler
    // unconditional. Pixels:
    //   m_neutralNormal  RGBA8_UNORM (128,128,255,255)  → (0,0,1) tangent
    //                                                      = no perturbation
    //   m_whiteLinear    RGBA8_UNORM (255,255,255,255)  → identity multiply
    //                                                      shared by MR + AO stubs



    // Phase 3.7+ — invariants checker. Called at the tail of Engine::Engine
    // after every init* has run. Asserts that the schemas match.
    void validateRenderSchema() const;

    // Skinning (Phase 7): dynamic SSBO for all joint matrices across all scenes.
    std::vector<std::unique_ptr<vk::Buffer>> m_jointBuffers;
    std::vector<math::mat4>                  m_masterJointMatrices;
    std::uint32_t                            m_jointAllocOffset = 0; // in number of mat4s
    
    // (`m_cfg.quality.X = true`) has its required runtime resource live;
    // accumulates failures and throws once with the full list. Single-shot
    // safety net that turns silent half-init into a clear startup error
    // (mirrors the Renderer::validatePostInit pattern in MetadojoXR).
    void validatePostInit();
    bool refractionRuntimeResourcesAvailable() const;
    void ensureRefractionRuntimeResources();
    void initSharedBuffers();
    void initPerFrame();
    void initInstanceArenas();
    void initHdrTargets();           // Phase 2.1
    void initPostPipeline();         // Phase 2.1
    // Phase 4.opt — translate the live quality flags + scalar tuning knobs
    // into one PostProcessPushConstantBlock. Lifted out of runFrame for
    // readability; pure function of `m_cfg`. Disabled features collapse
    // to bit-identical bypass via their `*Strength = 0` field — keeps the
    // post pipeline single-path.
    
    // True when post.frag has a live depth consumer this frame. Mirrors
    // shaders/post.frag::postDepthConsumersEnabled(): AO, SSR, or volumetric
    // fog with non-zero strength. Lets Basic/Mobile skip a redundant
    // depth->sampled transition when post only needs HDR/bloom.
    bool postDepthConsumersRequired() const;
    // True when post.frag has an active consumer for the world-space normal
    // G-buffer. This helper drives the descriptor source and the scene
    // render-surface mode together, so SSR/GTAO are the only features that
    // pay the normal attachment write cost.
    bool normalGBufferRequired() const;
    void refreshNormalGBufferMode();
    void rewritePostGbufferDescriptors();
                void refreshRefractionRuntimeState();

    void destroyHdrTargets();        // recreate on resize


    // Shared live-quality setter path: mutate the canonical config slot,
    // run the smallest runtime refresh hook that keeps descriptors/resources
    // honest, and roll back if that hook fails.
    void refreshNone() {}
    template <typename T>
    void applyRuntimeQualityMutation(T& slot, T value, void (Engine::*refresh)()) {
        if (slot == value) {
            return;
        }
        const T previous = slot;
        slot = value;
        try {
            (this->*refresh)();
        } catch (...) {
            slot = previous;
            throw;
        }
    }

    // Phase 3.3: low-level glyph-quad emission. Called from
    // Drawable::drawText, which is the only public entry point.
    void emitTextGlyphs(std::string_view  text,
                         math::vec2        anchorPx,
                         float             pxSize,
                         const math::vec4& color);
    pbr::AtmosphereBlock packAtmosphere(const pbr::Atmosphere& a);




    // EDUCATIONAL: Engine state variables. 
    // The previous monolithic 450-line `runFrame` and its sub-steps have been completely 
    // decoupled (Phase 3). Orchestration is now handled via `FrameOrchestrator` and `ViewOrchestrator`.
    Config                            m_cfg;
    vk::Context*                      m_ctx;
    vk::Swapchain*                    m_swap;
    vk::FrameLoop*                    m_loop;
    std::unique_ptr<vk::Image>        m_whiteAlbedo;
    // Phase 4.opt — neutral material stubs for normal/MRAO/occlusion slots
    // (emissive reuses m_whiteAlbedo). See `initMaterialStubs` for the
    // pixel values; each stub is bound when the corresponding scene
    // texture slot is unset, so mesh.frag's sampler reads always succeed
    // without per-material branching.
    // KHR_materials_anisotropy neutral stub: RGBA8_UNORM (255,128,255,255).
    // R=1.0, G≈0.502 → decoded direction (1.0, ~0.004) → atan2 ≈ 0 rad.
    // B=1.0 → strength multiplier = 1.0. m_whiteLinear is wrong here
    // (R=G=1 → atan(1,1)=π/4 adds spurious 45° rotation to every material).
    // Phase 3.7+ — 1×1 RGBA16F black stub used as the descriptor-binding
    // fallback for HDR-format sampled inputs whose feature is disabled
    // (post.kPostBloomBinding when `quality.bloomEnabled = false`,
    // view-set.kOpaqueSceneMapBinding when `quality.refractionEnabled = false`).
    // Format mirrors `m_cfg.postProcess.hdrFormat` so the descriptor type-checks against
    // the same sampler the live target uses; size = 1×1×8B → trivial cost.
    std::unique_ptr<vk::Image>        m_blackStubHDR;

    // Phase 3.7+ — environment IBL cubes. When `quality.envIBLEnabled` is
    // off, only `m_envCubeStub` (1×1×6 black) is allocated and bound at
    // both binding 5 and binding 6 — mesh.frag's `envIBLActive` gate then
    // routes ambient through the analytical-sky fallback (host writes
    // `atmosControl.z = 0`). When envIBL is on, `m_envIrradianceCube` and
    // `m_envRadianceCube` carry baked prefilter values from the active
    // atmosphere; the stub stays around as a safe fallback during bake.
    //
    // Format mirrors `m_cfg.postProcess.hdrFormat` so the same `m_envCubeSampler` (LINEAR
    // + mipmap LINEAR) handles both. The radiance cube is mipped (one mip per
    // roughness level — see kEnvRadianceMips); the irradiance cube is single-
    // mip (already low-frequency by integration). All cubes use
    // VK_IMAGE_VIEW_TYPE_CUBE so mesh.frag declares them as `samplerCube`.


    // Last atmosphere applied via `setAtmosphere(...)`. Held on the engine
    // so the constructor's deferred IBL bake can run with the same value
    // the descriptor UBO currently holds, without requiring the demo to
    // call `setAtmosphere` explicitly. Updated on every `setAtmosphere`.
    pbr::Atmosphere                   m_currentAtmosphere{};
    pbr::Weather                      m_currentWeather{};
    pbr::LightSourceRegistry          m_currentLights{};
    friend class ScenePass;

    // ─── Timeline drivers ──────────────────────────────────────────────────
    // Each TimelineDriver<T> encapsulates install/clear/advance plus the
    // three scalars (optional<T>, cycleSeconds, accum) that the old per-
    // driver blocks each repeated verbatim.  Adding a new timeline type
    // now costs one line here and three one-liners in Engine.cpp.
    // See pbr/TimelineDriver.h for the fmod precision rationale.
    // (it enters the render path as an explicit `runFrame` parameter), so
    // the driver's sink writes here and the caller reads it via
    // `sampledCamera()`. Default-constructed pose is the P1 sentinel.



    std::unique_ptr<IBLPass>          m_iblPass;
    VkDescriptorSetLayout             m_materialSetLayout = VK_NULL_HANDLE;
    std::unique_ptr<vk::DescriptorAllocator> m_descAlloc;
    std::unique_ptr<MeshPass>         m_meshPass;


    std::vector<std::unique_ptr<vk::Buffer>> m_atmosBuffers;
    std::vector<std::unique_ptr<vk::Buffer>> m_lightsBuffers;
    // Phase 3.7+ — host-side cache of the first directional light's
    // direction + radiance, captured in `setLights`. Used to populate the
    // ViewBlock's `sunDirParam` / `sunColorScatter` slots each frame so
    // post.frag can compute the volumetric Mie in-scattering contribution
    // without rebinding LightsBlock into the post pipeline. `dirToSun` is
    // the *to-light* direction (negated from the registry's "from light
    // to scene" convention); `color` is pre-multiplied by radiance so the
    // shader stays simple. Defaults read as "no sun" (zero color), which
    // makes the Mie term collapse to vec3(0).
    math::vec3                        m_firstDirToSun  = math::vec3(0.0f, 1.0f, 0.0f);
    math::vec3                        m_firstDirColor  = math::vec3(0.0f);

    std::unique_ptr<core::TaskGraph>  m_taskGraph;
    std::unique_ptr<vk::AsyncUploader> m_asyncUploader;

    std::unique_ptr<DrawQueue>        m_drawQueue;

    std::unique_ptr<MaterialLibrary> m_materialLibrary;

    std::mutex m_acquireMutex;
    std::vector<std::shared_ptr<vk::Image>> m_pendingAcquires;
    std::vector<BufferAcquire> m_pendingBufferAcquires;

    // ─── HDR + post-pass (Phase 2.1) ──────────────────────────────────────
    VkExtent2D m_hdrExtent = {0, 0};
    std::unique_ptr<PostProcessPipeline> m_postPipeline;
    std::unique_ptr<FrameOrchestrator> m_orchestrator;
    std::unique_ptr<ViewOrchestrator> m_viewOrchestrator;
    PostProcessPipeline* postPipeline() const { return m_postPipeline.get(); }

    // Polymorphic container for rendering passes (Slice 1 Render Graph unification)
    
    std::unique_ptr<TextPass>        m_ownedTextPass;
    

    // ─── HDR bloom (Phase 3.0 slice B) ────────────────────────────────────
    // One mip-chain image per frame-in-flight. Each chain holds
    // `m_cfg.bloomMipCount` levels (≤ pbr::kMaxBloomMips), at half-res of
    // the HDR target stepped down by 2× per mip. Each level exposes its
    // own VkImageView (single-mip subresource — used both as render target
    // and as descriptor source) plus a descriptor set that samples *that*
    // mip. Pipelines are shared across frames; only the per-mip views and
    // descriptor sets are per-frame.
    //
    // The bloom pass runs strictly between Pass 2 (scene → HDR) and Pass 3
    // (HDR → swapchain tonemap), so the HDR target's SHADER_READ_ONLY
    // transition (formerly emitted before tonemap) now happens before
    // bright extract; tonemap later samples the same HDR view (still
    // SHADER_READ_ONLY) plus mip 0 of this chain (binding 1).
    
    


    // ─── Shadow pass (Phase 2.0 → Phase 3.1 PSSM) ─────────────────────────
    std::unique_ptr<ShadowPass>       m_shadowPass;
    ShadowPass* shadowPass() { return m_shadowPass.get(); }
    const ShadowPass* shadowPass() const { return m_shadowPass.get(); }

    // Per-camera near/far cached during runFrame so the cascade splits can
    // be applied to the actual camera the user supplied (which may differ
    // from cfg.shadow.shadowZNear/shadowZFar — those stay as the upper bound).
    // Last-frame view·projection. Cached at the top of `runFrame` (after
    // the matrices are built but before the user's submit lambda runs)
    // so callers inside that lambda can use `projectToScreen` to follow a
    // world point with screen-space text / overlays. Identity until the
    // first frame completes; calls before then get an empty optional.

    // ─── Text overlay (Phase 3.3) ─────────────────────────────────────────
    std::unique_ptr<ScenePass>           m_scenePass;
    ScenePass* scenePass() const { return m_scenePass.get(); }

    std::unique_ptr<vk::RenderGraph>     m_renderGraph;
    
    // Per-frame view resources
    TextPass* m_textPass = nullptr;
    TextPass* textPass() { return m_textPass; }
    [[nodiscard]] VkExtent2D currentExtent() const noexcept { return m_swap->extent(); }
    
    // Live framebuffer extent captured at the top of `runFrame`. Read by
    // `emitTextGlyphs` to convert pixel-space anchors into NDC during the
    // user draw callback, where we don't have direct access to the
    // FrameContext.
    VkExtent2D                        m_currentFbExtent = {0, 0};

    std::vector<Drawable::Item> m_lastDrawableItems;
    FrameRenderPlan m_lastRenderPlan;

    // Phase 3.9 — Time tracker for animated post effects (Film Grain)
    float                             m_elapsedTime = 0.0f;
};

}  // namespace mgfx
