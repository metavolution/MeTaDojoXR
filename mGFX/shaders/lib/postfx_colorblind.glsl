// postfx_colorblind.glsl — Phase 38.0: Screen Space Color Blindness Simulation
// Simulates different forms of color blindness (Protanopia, Deuteranopia, Tritanopia)
// for accessibility testing. This operates on the final linear (or sRGB) color.

// Matrices for simulating color vision deficiency.
// These matrices convert an RGB color to the simulated perception of a color-blind user.
// Since GLSL matrices are column-major, these are written column by column.

// Protanopia (Red-blindness)
const mat3 CVD_PROTANOPIA = mat3(
    0.56667, 0.55833, 0.00000,  // col 0
    0.43333, 0.44167, 0.24167,  // col 1
    0.00000, 0.00000, 0.75833   // col 2
);

// Deuteranopia (Green-blindness)
const mat3 CVD_DEUTERANOPIA = mat3(
    0.62500, 0.70000, 0.00000,  // col 0
    0.37500, 0.30000, 0.30000,  // col 1
    0.00000, 0.00000, 0.70000   // col 2
);

// Tritanopia (Blue-blindness)
const mat3 CVD_TRITANOPIA = mat3(
    0.95000, 0.00000, 0.00000,  // col 0
    0.05000, 0.43333, 0.47500,  // col 1
    0.00000, 0.56667, 0.52500   // col 2
);

// type: 0 = None, 1 = Protanopia, 2 = Deuteranopia, 3 = Tritanopia
vec3 applyColorBlindness(vec3 color, int type, float strength) {
    if (strength <= 0.0) return color;

    vec3 simulated = color;
    if (type == 1) {
        simulated = CVD_PROTANOPIA * color;
    } else if (type == 2) {
        simulated = CVD_DEUTERANOPIA * color;
    } else if (type == 3) {
        simulated = CVD_TRITANOPIA * color;
    }

    return mix(color, simulated, clamp(strength, 0.0, 1.0));
}
