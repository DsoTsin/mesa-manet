#version 450
layout(early_fragment_tests) in;
layout(push_constant) uniform Parameters {
    vec4 color;
    float depth;
} parameters;
layout(location = 0) out vec4 output_color;
void main() {
    output_color = parameters.color;
}
