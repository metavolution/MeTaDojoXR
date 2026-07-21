// shaders/lib/postfx_dof.glsl
// Phase 4.1 — Depth of Field
// Included in post.frag

#ifndef MGFX_SHADERS_LIB_POSTFX_DOF_GLSL
#define MGFX_SHADERS_LIB_POSTFX_DOF_GLSL

vec3 applyDepthOfField(vec3 centerColor, vec2 uv, float centerDepth) {
    if (settings.dofStrength <= 0.0) return centerColor;

    vec3 worldPos = reconstructWorldPos(uv, centerDepth);
    float distanceToCamera = length(worldPos - view.eyePosWorld.xyz);
    
    // Calculate circle of confusion (CoC)
    // dofFocusRange defines the depth slice where CoC is 0.
    float coc = abs(distanceToCamera - settings.dofFocusDistance) - settings.dofFocusRange;
    coc = clamp(coc * 0.1, 0.0, 1.0); // simple scale factor for blur amount

    float blurRadius = coc * settings.dofBlurRadius * settings.dofStrength;
    if (blurRadius < 0.001) return centerColor;

    vec3 blurColor = centerColor;
    float weightSum = 1.0;

    // Golden angle Vogel disc for bokeh-like blur
    const float theta = 2.3999632;
    const int samples = 16;
    for (int i = 1; i < samples; i++) {
        float r = sqrt(float(i) + 0.5) / sqrt(float(samples));
        float a = float(i) * theta;
        vec2 offset = vec2(cos(a), sin(a)) * r * blurRadius;
        
        vec2 sampleUV = clamp(uv + offset, 0.0, 1.0);
        
        vec3 sampleColor = texture(hdrColor, sampleUV).rgb;
        vec3 sampleBloom = texture(bloomColor, sampleUV).rgb * pc.bloomStrength;
        
        // Weight samples based on their depth (optional, prevents background bleeding into foreground, 
        // but for a fast post-process, simple box/Vogel weight is okay)
        float sDepth = texture(depthMap, sampleUV).r;
        vec3 sWorldPos = reconstructWorldPos(sampleUV, sDepth);
        float sDistance = length(sWorldPos - view.eyePosWorld.xyz);
        
        // Prevent background bleeding into sharp foreground
        float sCoc = clamp((abs(sDistance - settings.dofFocusDistance) - settings.dofFocusRange) * 0.1, 0.0, 1.0);
        float weight = mix(1.0, 0.1, step(sCoc + 0.1, coc)); // Less weight if sample is sharper than center
        
        blurColor += (sampleColor + sampleBloom) * pc.exposure * weight;
        weightSum += weight;
    }
    
    return blurColor / weightSum;
}

#endif // MGFX_SHADERS_LIB_POSTFX_DOF_GLSL
