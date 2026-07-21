// shaders/lib/postfx_bleachbypass.glsl
// Phase 62.0: Screen Space Bleach Bypass Effect
// Bypasses the bleach step in film processing, resulting in high contrast and low saturation.

vec3 applyBleachBypass(vec3 color, float strength) {
    if (strength <= 0.0) return color;

    // Standard luminance weights
    float lum = dot(color, vec3(0.2126, 0.7152, 0.0722));
    
    // The bleach bypass process essentially overlays the luminance back onto the original color.
    // Overlay blending mode:
    // If base < 0.5: 2 * base * blend
    // Else:          1 - 2 * (1 - base) * (1 - blend)
    // Here base is the luminance, and blend is the original color.
    
    vec3 result;
    
    if (lum < 0.5) {
        result = 2.0 * lum * color;
    } else {
        result = 1.0 - 2.0 * (1.0 - lum) * (1.0 - color);
    }
    
    return mix(color, result, strength);
}
