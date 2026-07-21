// Pipeline.cpp — graphics pipeline using Vulkan 1.3 dynamic rendering.

#include "mgfx/vk/Pipeline.h"
#include "mgfx/vk/Context.h"
#include "mgfx/vk/Common.h"

#include <array>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace mgfx::vk {

namespace {

std::vector<char> readFile(const std::string& path) {
    std::ifstream f(path, std::ios::ate | std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("failed to open shader file: " + path);
    }
    const std::size_t size = static_cast<std::size_t>(f.tellg());
    std::vector<char> buf(size);
    f.seekg(0);
    f.read(buf.data(), static_cast<std::streamsize>(size));
    return buf;
}

}  // namespace

VkShaderModule Pipeline::loadShader(const std::string& path) const {
    const auto bytes = readFile(path);
    if (bytes.size() % 4 != 0) {
        throw std::runtime_error("SPIR-V file size must be a multiple of 4: " + path);
    }
    VkShaderModuleCreateInfo smci{};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = bytes.size();
    smci.pCode    = reinterpret_cast<const std::uint32_t*>(bytes.data());

    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(m_ctx->device().logical(), &smci, nullptr, &mod));
    return mod;
}

Pipeline::Pipeline(Context& ctx, const CreateInfo& info) : m_ctx(&ctx) {
    auto& dev = ctx.device();

    // ─── Pipeline layout: push constants + descriptor set layouts ─────────
    VkPushConstantRange pcr{};
    pcr.stageFlags = info.pushConstantStages;
    pcr.offset     = 0;
    pcr.size       = info.pushConstantSize;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = static_cast<std::uint32_t>(info.setLayouts.size());
    plci.pSetLayouts            = info.setLayouts.empty() ? nullptr : info.setLayouts.data();
    plci.pushConstantRangeCount = (info.pushConstantSize > 0) ? 1 : 0;
    plci.pPushConstantRanges    = (info.pushConstantSize > 0) ? &pcr : nullptr;
    VK_CHECK(vkCreatePipelineLayout(dev.logical(), &plci, nullptr, &m_pipelineLayout));

    // ─── Shader stages ────────────────────────────────────────────────────
    VkShaderModule vsMod = loadShader(info.vertexShaderPath);
    VkShaderModule fsMod = loadShader(info.fragmentShaderPath);

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vsMod;
    stages[0].pName  = "main";
    stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fsMod;
    stages[1].pName  = "main";
    stages[1].pSpecializationInfo = info.fragmentSpecializationInfo;


    // ─── Vertex input ─────────────────────────────────────────────────────
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount   = static_cast<std::uint32_t>(info.vertexInput.bindings.size());
    vi.pVertexBindingDescriptions      = info.vertexInput.bindings.data();
    vi.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(info.vertexInput.attributes.size());
    vi.pVertexAttributeDescriptions    = info.vertexInput.attributes.data();

    // ─── Input assembly ───────────────────────────────────────────────────
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    // ─── Viewport / scissor (dynamic) ─────────────────────────────────────
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount  = 1;

    // ─── Rasterization ────────────────────────────────────────────────────
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = info.cullMode;
    // Default CW pairs with the Y-flip in math::perspectiveVk (principle
    // P6). Post-pass full-screen triangles override to CCW.
    rs.frontFace   = info.frontFace;
    rs.lineWidth   = 1.0f;

    // ─── Multisample ──────────────────────────────────────────────────────
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // ─── Depth/stencil ────────────────────────────────────────────────────
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType                 = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable       = info.depthTest ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable      = (info.depthTest && info.depthWrite) ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp        = VK_COMPARE_OP_LESS;
    ds.depthBoundsTestEnable = VK_FALSE;
    ds.stencilTestEnable     = VK_FALSE;

    // ─── Color blend ──────────────────────────────────────────────────────
    // Depth-only passes (colorFormat = UNDEFINED) skip the color blend
    // attachment entirely; the dynamic-rendering colorAttachmentCount must
    // match what we declare here.
    const bool hasColor = (info.colorFormat != VK_FORMAT_UNDEFINED);

    VkPipelineColorBlendAttachmentState att{};
    att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
                       | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    att.blendEnable    = (info.alphaBlend || info.additiveBlend) ? VK_TRUE : VK_FALSE;
    if (info.alphaBlend) {
        att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        att.colorBlendOp        = VK_BLEND_OP_ADD;
        att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        att.alphaBlendOp        = VK_BLEND_OP_ADD;
    } else if (info.additiveBlend) {
        // Bloom upsample — pre-multiplied contribution, no alpha gate.
        att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        att.colorBlendOp        = VK_BLEND_OP_ADD;
        att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        att.alphaBlendOp        = VK_BLEND_OP_ADD;
    }
    // Phase 3.6 — replicate the blend attachment state across the primary
    // colour attachment + every additional one. With
    // `maskAdditionalAttachmentsForBlend = true`, the extras get
    // colorWriteMask = 0 — used by the translucent mesh pipeline so it
    // can share the same render-pass scope shape (2 attachments) as
    // opaque without disturbing the opaque-written normal G-buffer.
    const std::uint32_t totalColorAttachments =
        hasColor ? 1u + static_cast<std::uint32_t>(info.additionalColorFormats.size())
                 : 0u;
    std::vector<VkPipelineColorBlendAttachmentState> blendAtts(totalColorAttachments, att);
    if (info.alphaBlend && info.maskAdditionalAttachmentsForBlend) {
        for (std::size_t i = 1; i < blendAtts.size(); ++i) {
            blendAtts[i].colorWriteMask = 0;
            blendAtts[i].blendEnable    = VK_FALSE;
        }
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = totalColorAttachments;
    cb.pAttachments    = totalColorAttachments > 0 ? blendAtts.data() : nullptr;

    // ─── Dynamic state ────────────────────────────────────────────────────
    std::array<VkDynamicState, 2> dynStates = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
    };
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = static_cast<std::uint32_t>(dynStates.size());
    dyn.pDynamicStates    = dynStates.data();

    // ─── Dynamic rendering (Vk1.3) ────────────────────────────────────────
    // Build the colour-format array from the primary `colorFormat` followed
    // by any `additionalColorFormats`. Single-attachment pipelines (the
    // historical case) get a 1-element array; multi-attachment pipelines
    // (Phase 3.6 SSR opaque pass: HDR + normal G-buffer) get N+1.
    std::vector<VkFormat> colorFormats;
    if (hasColor) {
        colorFormats.reserve(1 + info.additionalColorFormats.size());
        colorFormats.push_back(info.colorFormat);
        for (VkFormat f : info.additionalColorFormats) {
            colorFormats.push_back(f);
        }
    }
    VkPipelineRenderingCreateInfo prci{};
    prci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount    = hasColor
                                       ? static_cast<std::uint32_t>(colorFormats.size())
                                       : 0u;
    prci.pColorAttachmentFormats = hasColor ? colorFormats.data() : nullptr;
    // depthFormat == VK_FORMAT_UNDEFINED ⇒ no depth attachment. Pair with
    // depthTest=false in CreateInfo for color-only passes (post.frag).
    prci.depthAttachmentFormat   = info.depthTest ? info.depthFormat : VK_FORMAT_UNDEFINED;

    // ─── Pipeline ─────────────────────────────────────────────────────────
    VkGraphicsPipelineCreateInfo pci{};
    pci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pci.pNext               = &prci;
    pci.stageCount          = static_cast<std::uint32_t>(stages.size());
    pci.pStages             = stages.data();
    pci.pVertexInputState   = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState      = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState   = &ms;
    pci.pDepthStencilState  = &ds;
    pci.pColorBlendState    = &cb;
    pci.pDynamicState       = &dyn;
    pci.layout              = m_pipelineLayout;
    pci.renderPass          = VK_NULL_HANDLE;  // dynamic rendering — no render pass
    pci.subpass             = 0;

    VK_CHECK(vkCreateGraphicsPipelines(dev.logical(), VK_NULL_HANDLE, 1,
                                       &pci, nullptr, &m_pipeline));

    vkDestroyShaderModule(dev.logical(), vsMod, nullptr);
    vkDestroyShaderModule(dev.logical(), fsMod, nullptr);
}

Pipeline::Pipeline(Context& ctx, const ComputeCreateInfo& info) : m_ctx(&ctx) {
    auto& dev = ctx.device();

    VkPushConstantRange pcr{};
    pcr.stageFlags = info.pushConstantStages;
    pcr.offset     = 0;
    pcr.size       = info.pushConstantSize;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = static_cast<std::uint32_t>(info.setLayouts.size());
    plci.pSetLayouts            = info.setLayouts.empty() ? nullptr : info.setLayouts.data();
    plci.pushConstantRangeCount = (info.pushConstantSize > 0) ? 1 : 0;
    plci.pPushConstantRanges    = (info.pushConstantSize > 0) ? &pcr : nullptr;
    VK_CHECK(vkCreatePipelineLayout(dev.logical(), &plci, nullptr, &m_pipelineLayout));

    VkShaderModule csMod = loadShader(info.computeShaderPath);

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = csMod;
    stage.pName  = "main";
    stage.pSpecializationInfo = info.computeSpecializationInfo;


    VkComputePipelineCreateInfo cpi{};
    cpi.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage  = stage;
    cpi.layout = m_pipelineLayout;

    VK_CHECK(vkCreateComputePipelines(dev.logical(), VK_NULL_HANDLE, 1, &cpi, nullptr, &m_pipeline));

    vkDestroyShaderModule(dev.logical(), csMod, nullptr);
}

Pipeline::~Pipeline() {
    if (!m_ctx) return;
    auto dev = m_ctx->device().logical();
    if (dev == VK_NULL_HANDLE) return;
    if (m_pipeline)       { vkDestroyPipeline(dev, m_pipeline, nullptr);             m_pipeline = VK_NULL_HANDLE; }
    if (m_pipelineLayout) { vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr); m_pipelineLayout = VK_NULL_HANDLE; }
}

void Pipeline::bindAndSetViewport(VkCommandBuffer cmd, VkExtent2D extent) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline);

    VkViewport vp{};
    vp.x        = 0.0f;
    vp.y        = 0.0f;
    vp.width    = static_cast<float>(extent.width);
    vp.height   = static_cast<float>(extent.height);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &vp);

    VkRect2D sc{};
    sc.offset = {0, 0};
    sc.extent = extent;
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

}  // namespace mgfx::vk
