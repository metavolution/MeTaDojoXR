#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Buffer.h"
#include "mgfx/pbr/Atmosphere.h"
#include "mgfx/pbr/IBLBakeDriver.h"
#include "mgfx/pbr/IBLBakeScheduler.h"

#include <memory>
#include <vector>
#include <optional>

namespace mgfx {

struct IBLPassConfig {
    bool enabled = true;
    VkFormat hdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
};

class IBLPass {
public:
    IBLPass(vk::Context* ctx, const IBLPassConfig& cfg);
    ~IBLPass();

    void initialize();
    void destroy();

    void bakeEnvCubes(const pbr::Atmosphere& atmos);
    void tickIBL(VkCommandBuffer cmd, const pbr::Atmosphere& currentAtmosphere);

    bool envCubesBaked() const { return m_envCubesBaked; }
    VkSampler sampler() const { return m_envCubeSampler; }
    VkImageView irradianceView() const { return m_envIrradianceCube.view; }
    VkImageView radianceView() const { return m_envRadianceCube.view; }
    VkImageView stubView() const { return m_envCubeStub.view; }
    std::uint32_t activeFaces() const { return m_activeFaces; }

    void validate(std::vector<std::string>& failures) const;

private:
    void uploadBakedCubes(VkCommandBuffer cmd);

    struct EnvCube {
        VkImage        image     = VK_NULL_HANDLE;
        VkDeviceMemory memory    = VK_NULL_HANDLE;
        VkImageView    view      = VK_NULL_HANDLE;
        std::uint32_t  size      = 0;
        std::uint32_t  mipLevels = 1;
    };

    vk::Context* m_ctx = nullptr;
    IBLPassConfig m_cfg;

    EnvCube m_envIrradianceCube;
    EnvCube m_envRadianceCube;
    EnvCube m_envCubeStub;
    VkSampler m_envCubeSampler = VK_NULL_HANDLE;

    pbr::Atmosphere m_lastBakedAtmosphere{};
    bool m_envCubesBaked = false;
    std::uint32_t m_activeFaces = 0;

    std::unique_ptr<vk::Buffer>       m_iblStagingBuf{};
    std::optional<pbr::IBLBakeDriver> m_iblDriver{};
    VkDeviceSize                      m_iblBakeCursor  = 0;
    std::vector<pbr::IBLBakeTile>     m_iblTileScratch{};
};

} // namespace mgfx
