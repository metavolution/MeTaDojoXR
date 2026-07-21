// postfx_colorinvert.glsl
// Phase 56.0: Screen Space Color Invert / Negative Film Effect
//
// Inverts the color channels (1.0 - color) to simulate a negative film or
// surreal retro aesthetic. Best applied post-tonemapping where color ranges are [0..1].

vec3 applyColorInvert(vec3 color, float strength) {
    if (strength <= 0.0) return color;
    vec3 inverted = vec3(1.0) - color;
    return mix(color, inverted, clamp(strength, 0.0, 1.0));
}
